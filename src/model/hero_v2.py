import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch
from transformers import AutoModel

from src.model.gat_network import GATNet


class HeroV2(nn.Module):
    def __init__(
            self,
            embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
            hidden_dim: int = 128,
            projection_dim: int = 64,
            dropout: float = 0.2,
            gnn_num_layers: int = 3,
            attention_heads: int = 4,
    ):
        super().__init__()

        if hidden_dim % attention_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by attention_heads={attention_heads}"
            )

        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim

        self.embedding_model = AutoModel.from_pretrained(embedding_model_name)
        text_embedding_dim = self.embedding_model.config.hidden_size

        self.token_projector = nn.Sequential(
            nn.Linear(text_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.query_projector = self.build_projection_head(hidden_dim, projection_dim, dropout)
        self.sql_projector = self.build_projection_head(hidden_dim, projection_dim, dropout)
        self.graph_projector = self.build_projection_head(hidden_dim, projection_dim, dropout)

        self.ast_graph_encoder = GATNet(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=gnn_num_layers,
            dropout=dropout,
        )
        self.lp_graph_encoder = GATNet(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=gnn_num_layers,
            dropout=dropout,
        )

        self.lp_node_fuser = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_condition_gate = nn.Sequential(
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

        self.query_sql_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.sql_query_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.query_graph_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.graph_query_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.sql_graph_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.graph_sql_attention = nn.MultiheadAttention(
            hidden_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.interaction_projector = nn.Sequential(
            nn.Linear(4 * projection_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.context_projector = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(9 * projection_dim, 4 * projection_dim),
            nn.LayerNorm(4 * projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * projection_dim, projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, 1),
        )

        for param in self.embedding_model.parameters():
            param.requires_grad = False

    @staticmethod
    def build_projection_head(input_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim),
        )

    def forward(
            self,
            query_input_ids: Tensor,
            query_attention_mask: Tensor,
            sql_input_ids: Tensor,
            sql_attention_mask: Tensor,
            graph_batch: Batch,
    ):
        query_mask = query_attention_mask.bool()
        sql_mask = sql_attention_mask.bool()

        query_states, query_hidden = self.encode_text_features(
            query_input_ids,
            query_attention_mask,
        )
        sql_states, sql_hidden = self.encode_text_features(
            sql_input_ids,
            sql_attention_mask,
        )
        graph_states, graph_mask = self.encode_lp_graph_nodes(graph_batch)
        conditioned_graph_states = self.condition_graph_nodes(graph_states, graph_mask, query_hidden)

        query_embedding = self.query_projector(query_hidden)
        sql_embedding = self.sql_projector(sql_hidden)
        graph_hidden = self.masked_mean_pool(conditioned_graph_states, graph_mask)
        graph_embedding = self.graph_projector(graph_hidden)

        query_sql_interaction = self.build_interaction(query_embedding, sql_embedding)
        query_graph_interaction = self.build_interaction(query_embedding, graph_embedding)
        sql_graph_interaction = self.build_interaction(sql_embedding, graph_embedding)

        query_sql_context = self.bidirectional_context(
            query_states,
            query_mask,
            sql_states,
            sql_mask,
            self.query_sql_attention,
            self.sql_query_attention,
        )
        query_graph_context = self.bidirectional_context(
            query_states,
            query_mask,
            conditioned_graph_states,
            graph_mask,
            self.query_graph_attention,
            self.graph_query_attention,
        )
        sql_graph_context = self.bidirectional_context(
            sql_states,
            sql_mask,
            conditioned_graph_states,
            graph_mask,
            self.sql_graph_attention,
            self.graph_sql_attention,
        )

        fusion_embedding = torch.cat(
            [
                query_embedding,
                sql_embedding,
                graph_embedding,
                query_sql_interaction,
                query_graph_interaction,
                sql_graph_interaction,
                query_sql_context,
                query_graph_context,
                sql_graph_context,
            ],
            dim=-1,
        )
        logits = self.classifier(fusion_embedding)

        return logits.squeeze(1)

    def encode_text_features(self, input_ids: Tensor, attention_mask: Tensor):
        outputs = self.embedding_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        token_states = self.token_projector(outputs.last_hidden_state)
        pooled_states = self.last_token_pool(token_states, attention_mask)
        return token_states, pooled_states

    def encode_lp_graph_nodes(self, graph_batch: Batch):
        num_graphs = graph_batch.ptr.shape[0] - 1
        _, property_embedding = self.encode_text_features(
            graph_batch.graph_attributes_input_ids,
            graph_batch.graph_attributes_attention_mask,
        )

        node_ast_embeddings = []
        for node_ast in graph_batch.graph_node_asts:
            node_ast_embedding = self.encode_ast_graph(node_ast)
            node_ast_embeddings.append(node_ast_embedding)

        if node_ast_embeddings:
            node_ast_embeddings = torch.cat(node_ast_embeddings, dim=0)
        else:
            node_ast_embeddings = property_embedding.new_zeros((0, self.hidden_dim))

        fused_node_features = self.lp_node_fuser(
            torch.cat(
                [
                    property_embedding,
                    node_ast_embeddings,
                    torch.abs(property_embedding - node_ast_embeddings),
                    property_embedding * node_ast_embeddings,
                ],
                dim=-1,
            )
        )

        if fused_node_features.shape[0] == 0:
            return (
                property_embedding.new_zeros((num_graphs, 0, self.hidden_dim)),
                property_embedding.new_zeros((num_graphs, 0), dtype=torch.bool),
            )

        lp_node_states = self.lp_graph_encoder(
            fused_node_features,
            graph_batch.edge_index,
            graph_batch.batch,
            need_pool=False,
        )
        dense_node_states, node_mask = to_dense_batch(
            lp_node_states,
            graph_batch.batch,
            batch_size=num_graphs,
        )
        return dense_node_states, node_mask

    def condition_graph_nodes(
            self,
            graph_states: Tensor,
            graph_mask: Tensor,
            query_hidden: Tensor,
    ) -> Tensor:
        if graph_states.shape[1] == 0:
            return graph_states

        expanded_query = query_hidden.unsqueeze(1).expand(-1, graph_states.shape[1], -1)
        gate_input = torch.cat(
            [
                graph_states,
                expanded_query,
                torch.abs(graph_states - expanded_query),
                graph_states * expanded_query,
            ],
            dim=-1,
        )
        gates = self.query_condition_gate(gate_input)
        conditioned_states = graph_states * gates
        conditioned_states = conditioned_states * graph_mask.unsqueeze(-1)
        return conditioned_states

    def encode_ast_graph(self, graph_batch: Batch):
        graph_ptr = graph_batch.ptr
        num_graphs = graph_ptr.shape[0] - 1

        if len(graph_batch.batch) == 0:
            return torch.zeros(num_graphs, self.hidden_dim, device=graph_ptr.device)

        num_agg_graphs = graph_batch.batch.max().item() + 1
        num_padding_graphs = num_graphs - num_agg_graphs

        _, property_embedding = self.encode_text_features(
            graph_batch.graph_attributes_input_ids,
            graph_batch.graph_attributes_attention_mask,
        )
        agg_graph_embedding = self.ast_graph_encoder(
            property_embedding,
            graph_batch.edge_index,
            graph_batch.batch,
        )

        if num_padding_graphs == 0:
            return agg_graph_embedding

        padding_graph_embedding = torch.zeros(
            num_padding_graphs,
            self.hidden_dim,
            device=agg_graph_embedding.device,
            dtype=agg_graph_embedding.dtype,
        )
        return torch.cat([agg_graph_embedding, padding_graph_embedding], dim=0)

    def build_interaction(self, lhs_embedding: Tensor, rhs_embedding: Tensor) -> Tensor:
        return self.interaction_projector(
            torch.cat(
                [
                    lhs_embedding,
                    rhs_embedding,
                    torch.abs(lhs_embedding - rhs_embedding),
                    lhs_embedding * rhs_embedding,
                ],
                dim=-1,
            )
        )

    def bidirectional_context(
            self,
            src_states: Tensor,
            src_mask: Tensor,
            ref_states: Tensor,
            ref_mask: Tensor,
            src_attention: nn.MultiheadAttention,
            ref_attention: nn.MultiheadAttention,
    ) -> Tensor:
        batch_size = src_states.shape[0]
        if src_states.shape[1] == 0 or ref_states.shape[1] == 0:
            return src_states.new_zeros((batch_size, self.projection_dim))

        src_context, _ = src_attention(
            src_states,
            ref_states,
            ref_states,
            key_padding_mask=~ref_mask,
            need_weights=False,
        )
        ref_context, _ = ref_attention(
            ref_states,
            src_states,
            src_states,
            key_padding_mask=~src_mask,
            need_weights=False,
        )
        src_summary = self.masked_mean_pool(src_context, src_mask)
        ref_summary = self.masked_mean_pool(ref_context, ref_mask)
        return self.context_projector(torch.cat([src_summary, ref_summary], dim=-1))

    @staticmethod
    def masked_mean_pool(hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("masked_mean_pool expects a 3D tensor")
        if hidden_states.shape[1] == 0:
            return hidden_states.new_zeros((hidden_states.shape[0], hidden_states.shape[-1]))

        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed_hidden = (hidden_states * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed_hidden / denom

    @staticmethod
    def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]

        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]


if __name__ == "__main__":
    from src.dataset.triple_stream_dataset import create_dataloader

    embedding_model_name = "Qwen/Qwen3-Embedding-0.6B"
    model = HeroV2(
        embedding_model_name=embedding_model_name,
    ).to("cuda")
    model.eval()

    _, _, test_loader = create_dataloader(
        "bird",
        batch_size=3,
        mode="test",
        method_name="herov2",
        embedding_model_name=embedding_model_name,
    )
    for batch in test_loader:
        with torch.no_grad():
            logits = model(
                query_input_ids=batch["query_input_ids"].to("cuda"),
                query_attention_mask=batch["query_attention_mask"].to("cuda"),
                sql_input_ids=batch["sql_input_ids"].to("cuda"),
                sql_attention_mask=batch["sql_attention_mask"].to("cuda"),
                graph_batch=batch["graph_batch"].to("cuda"),
            )
            probs = torch.sigmoid(logits).to("cpu")

        print(probs)
        print(batch["labels"])
        break