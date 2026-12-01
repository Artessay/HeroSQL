"""HeroSQL verifier: nested message passing over the hierarchical representation.

Inputs are context-guided embeddings (see ``src/model/context_encoder.py``) of
the question, the SQL query and every AST node of every logical-plan node.

* Lower level: a GAT runs over each AST (all LP-node attributes); AST node
  states are max-pooled into the LP-node embedding ``h_i``.
* Higher level: a GAT runs over the logical plan; LP-node states are
  max-pooled into the SQL embedding ``h_SQL``.
* Fusion: ``MLP([h_q; h_SQL; h_q * h_SQL])`` with a three-layer MLP outputs the
  logit of P(SQL is valid).

Post-hoc node scoring (no node-level supervision): the same fusion classifier
is applied to every LP-node state ``h_i`` instead of ``h_SQL``; low scores
point to sub-SQL fragments that are likely responsible for an error.

Ablations used in the paper share the same features:
``HeroWithoutAST`` uses only the AST roots (the textual LP node) as LP-node
features, and ``HeroWithoutASTLP`` uses only the context-guided embedding of
the full SQL text.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import global_max_pool
from torch_geometric.utils import to_undirected
from transformers import AutoConfig

from src.model.gat_network import GATNet


def _embedding_dim(embedding_model_name: str) -> int:
    config = AutoConfig.from_pretrained(embedding_model_name)
    return config.get_text_config().hidden_size


class Hero(nn.Module):
    use_lp = True
    use_ast = True

    def __init__(
            self,
            embedding_model_name: str = "Qwen/Qwen3-Embedding-0.6B",
            hidden_dim: int = 128,
            projection_dim: int = 64,
            dropout: float = 0.3,
            gnn_num_layers: int = 3,
            input_norm: bool = True,
            context_residual: bool = True,
    ):
        super().__init__()
        embedding_dim = _embedding_dim(embedding_model_name)
        self.embedding_dim = embedding_dim
        self.context_residual = context_residual and self.use_lp
        node_dim = 2 * embedding_dim if self.context_residual else embedding_dim

        # Per-dimension standardization of the frozen embeddings (their
        # hidden states are highly anisotropic); running statistics are
        # estimated on the training data.
        def norm() -> nn.Module:
            return nn.BatchNorm1d(embedding_dim, affine=False) if input_norm else nn.Identity()

        self.question_norm = norm()
        self.sql_norm = norm()
        self.node_norm = norm()

        self.question_projector = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )
        if self.use_lp:
            if self.use_ast:
                self.ast_encoder = GATNet(
                    input_dim=node_dim,
                    hidden_dim=hidden_dim,
                    num_layers=gnn_num_layers,
                    dropout=dropout,
                )
            self.lp_encoder = GATNet(
                input_dim=hidden_dim if self.use_ast else node_dim,
                hidden_dim=hidden_dim,
                num_layers=gnn_num_layers,
                dropout=dropout,
            )
            self.sql_projector = nn.Linear(hidden_dim, projection_dim)
        else:
            self.sql_projector = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, projection_dim),
            )
        # Three-layer MLP over [h_q; h_SQL; h_q * h_SQL].
        self.classifier = nn.Sequential(
            nn.Linear(3 * projection_dim, 3 * projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(3 * projection_dim, projection_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, 1),
        )

    # ------------------------------------------------------------------

    def forward(self, graph_batch: Batch) -> Tensor:
        question = self.question_projector(self.question_norm(graph_batch.question))
        if not self.use_lp:
            return self.fuse(question, self.sql_projector(self.sql_norm(graph_batch.sql)))
        lp_states, lp_batch = self.encode_lp_nodes(graph_batch)
        sql_embedding = global_max_pool(lp_states, lp_batch, size=question.size(0))
        return self.fuse(question, self.sql_projector(sql_embedding))

    @torch.no_grad()
    def score_nodes(self, graph_batch: Batch) -> tuple[Tensor, Tensor]:
        """Post-hoc P(valid) for the whole query and for every LP node."""
        if not self.use_lp:
            raise ValueError("Node scores require a model with logical-plan encoding")
        question = self.question_projector(self.question_norm(graph_batch.question))
        lp_states, lp_batch = self.encode_lp_nodes(graph_batch)
        sql_embedding = global_max_pool(lp_states, lp_batch, size=question.size(0))
        query_probs = torch.sigmoid(self.fuse(question, self.sql_projector(sql_embedding)))
        node_probs = torch.sigmoid(self.fuse(question[lp_batch], self.sql_projector(lp_states)))
        return query_probs, node_probs

    def fuse(self, question: Tensor, sql: Tensor) -> Tensor:
        fusion = torch.cat([question, sql, question * sql], dim=-1)
        return self.classifier(fusion).squeeze(-1)

    def encode_lp_nodes(self, graph_batch: Batch) -> tuple[Tensor, Tensor]:
        num_lp = graph_batch.num_lp
        lp_batch = torch.repeat_interleave(torch.arange(num_lp.numel(), device=num_lp.device), num_lp)
        total_lp = int(num_lp.sum())
        node_features = self.node_features(graph_batch, lp_batch)

        if self.use_ast:
            ast_states = self.ast_encoder(
                node_features,
                to_undirected(graph_batch.ast_edge_index, num_nodes=graph_batch.x.size(0)),
                graph_batch.ast_lp_index,
                need_pool=False,
            )
            lp_features = global_max_pool(ast_states, graph_batch.ast_lp_index, size=total_lp)
        else:
            roots = graph_batch.root_mask
            lp_features = node_features[roots]
            order = torch.argsort(graph_batch.ast_lp_index[roots])
            lp_features = lp_features[order]

        lp_states = self.lp_encoder(
            lp_features,
            to_undirected(graph_batch.lp_edge_index, num_nodes=total_lp),
            lp_batch,
            need_pool=False,
        )
        return lp_states, lp_batch

    def node_features(self, graph_batch: Batch, lp_batch: Tensor) -> Tensor:
        """Standardized node embeddings, optionally with their context residual.

        Every node is embedded in the context of the schema and the full SQL
        query, which dominates its embedding.  The residual with respect to
        the context-guided SQL embedding exposes the node-specific part.
        """
        nodes = self.node_norm(graph_batch.x)
        if not self.context_residual:
            return nodes
        sql = self.sql_norm(graph_batch.sql)
        sample_of_node = lp_batch[graph_batch.ast_lp_index]
        return torch.cat([nodes, nodes - sql[sample_of_node]], dim=-1)


class HeroWithoutAST(Hero):
    """Ablation: LP nodes are encoded from their textual attributes only."""

    use_ast = False


class HeroWithoutASTLP(Hero):
    """Ablation: the SQL query is encoded as plain (context-guided) text."""

    use_lp = False
    use_ast = False
