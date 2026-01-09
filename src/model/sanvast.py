import torch
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool

from src.model.lope import Lope

class Sanvast(Lope):
    def __init__(
            self,
            embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
            hidden_dim: int = 128,
            projection_dim: int = 64,
            dropout: float = 0.2,
            gnn_num_layers: int = 3,
    ):
        super().__init__(embedding_model_name, hidden_dim, projection_dim, dropout, gnn_num_layers)

    def forward(
            self, 
            query_input_ids: Tensor, 
            query_attention_mask: Tensor,
            graph_batch: Batch
    ):
        question_embedding = self.encode_text(
            query_input_ids, 
            query_attention_mask,
        )

        graph_embedding = self.encode_graph(graph_batch)
        pool_graph_embedding = global_add_pool(graph_embedding, graph_batch.batch)
        nodes_question_embeddings = self.expand_question_embedding(question_embedding, graph_batch.ptr)

        probs = self.fuse_question_and_graph(question_embedding, pool_graph_embedding)
        nodes_probs = self.fuse_question_and_graph(nodes_question_embeddings, graph_embedding)
        return {"probs": probs, "nodes_probs": nodes_probs}

    def fuse_question_and_graph(self, question_embedding: Tensor, graph_embedding: Tensor) -> Tensor:
        
        question_embedding = self.text_projector(question_embedding)
        graph_embedding = self.graph_projector(graph_embedding)

        hadamard_embedding = question_embedding * graph_embedding
        fusion_embedding = torch.cat([question_embedding, graph_embedding, hadamard_embedding], dim=1)
        logits = self.classifier(fusion_embedding)

        logits = logits.squeeze(1)
        probs = torch.sigmoid(logits)
        return probs

    def encode_graph(self, graph_batch: Batch):
        property_embedding = self.encode_text(
            graph_batch.graph_attributes_input_ids, 
            graph_batch.graph_attributes_attention_mask
        )
        
        return self.graph_encoder(property_embedding, graph_batch.edge_index, graph_batch.batch, need_pool=False)
    
    @staticmethod
    def expand_question_embedding(question_embedding: torch.Tensor, ptr):
        num_nodes_per_graph = ptr[1:] - ptr[:-1]
        nodes_question_embeddings = torch.cat([
            question_embedding[i].expand(num, -1) for i, num in enumerate(num_nodes_per_graph)
        ], dim=0)
        return nodes_question_embeddings

if __name__ == "__main__":
    from src.dataset.triple_stream_dataset import create_dataloader

    embedding_model_name = "Qwen/Qwen3-Embedding-0.6B"
    model = Sanvast(
        embedding_model_name = embedding_model_name,
    ).to('cuda')
    model.eval()

    _, _, test_loader = create_dataloader("bird", batch_size=3, mode="test", method_name="lope", embedding_model_name=embedding_model_name)
    for batch in test_loader:
        with torch.no_grad():
            result = model(
                query_input_ids=batch["query_input_ids"].to('cuda'),
                query_attention_mask=batch["query_attention_mask"].to('cuda'),
                graph_batch=batch["graph_batch"].to('cuda')
            )
            

        print(result)
        print(batch["labels"])
        break