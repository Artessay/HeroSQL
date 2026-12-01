"""Hierarchical intermediate representation (HIR) of a SQL query.

A logical plan (LP) graph produced by :mod:`src.analyzer.lp_parser` is turned
into the two-level structure of the paper:

* the LP graph ``G_LP`` whose nodes are relational operators ``(o_i, a_i)``;
* for every LP node, the abstract syntax tree ``A_i`` of *all* of its
  attributes (filter/join conditions, projected and aggregate expressions,
  group and sort keys, ...).  The AST root holds the full textual node
  ``o_i(a_i)``; its children are the attribute names and their expression
  trees.

Every AST node is later embedded with the context-guided encoder, and the
nested message passing network aggregates AST nodes into LP nodes and LP nodes
into the SQL embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data


ROOT_TEMPLATE = "Operator: {}\nAttributes: {}"
AST_NODE_TEMPLATE = "Operator: {}\nAST node: {}"


@dataclass(frozen=True)
class HierarchicalStructure:
    node_texts: list[str]          # one text per AST node, all LP nodes concatenated
    ast_lp_index: torch.Tensor     # [num_ast_nodes] LP node owning each AST node
    root_mask: torch.Tensor        # [num_ast_nodes] True for the root of each AST
    ast_edge_index: torch.Tensor   # [2, E_ast] child -> parent, sample-local indices
    lp_edge_index: torch.Tensor    # [2, E_lp] child -> parent
    num_lp_nodes: int


def build_hierarchy(graph: Data) -> HierarchicalStructure:
    property_graphs = getattr(graph, "property_graphs", None)
    if property_graphs is None:
        raise ValueError(
            "Logical-plan graph has no `property_graphs`; rebuild the plans with "
            "preprocess/rebuild_plans.py and the current sqlplan service."
        )

    node_texts: list[str] = []
    lp_index: list[int] = []
    root_mask: list[bool] = []
    edges: list[tuple[int, int]] = []
    for lp_node, (operator, attribute, property_graph) in enumerate(
        zip(graph.types, graph.properties, property_graphs)
    ):
        offset = len(node_texts)
        node_texts.append(ROOT_TEMPLATE.format(operator, attribute))
        lp_index.append(lp_node)
        root_mask.append(True)
        # Node 0 of a property graph is a placeholder that groups the
        # attributes; the LP-node root takes its place.
        for content in property_graph.properties[1:]:
            node_texts.append(AST_NODE_TEMPLATE.format(operator, content))
            lp_index.append(lp_node)
            root_mask.append(False)
        if property_graph.edge_index.numel() > 0:
            for source, target in property_graph.edge_index.t().tolist():
                edges.append((source + offset, target + offset))

    return HierarchicalStructure(
        node_texts=node_texts,
        ast_lp_index=torch.tensor(lp_index, dtype=torch.long),
        root_mask=torch.tensor(root_mask, dtype=torch.bool),
        ast_edge_index=_edge_tensor(edges),
        lp_edge_index=graph.edge_index.clone().long(),
        num_lp_nodes=int(graph.num_nodes),
    )


def _edge_tensor(edges: list[tuple[int, int]]) -> torch.Tensor:
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


class HierarchicalData(Data):
    """PyG sample holding pre-computed HIR features of one question-SQL pair.

    ``x`` are the AST node embeddings; ``ast_lp_index`` and ``lp_edge_index``
    index LP nodes and are therefore incremented by ``num_lp`` when batching.
    """

    def __inc__(self, key, value, *args, **kwargs):
        if key == "ast_edge_index":
            return self.x.size(0)
        if key in ("ast_lp_index", "lp_edge_index"):
            return int(self.num_lp)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ("ast_edge_index", "lp_edge_index"):
            return -1
        if key in ("question", "sql"):
            return 0
        return super().__cat_dim__(key, value, *args, **kwargs)


def make_hierarchical_data(
    structure_or_tensors: dict,
    question: torch.Tensor,
    sql: torch.Tensor,
    nodes: torch.Tensor,
    label: int | None = None,
) -> HierarchicalData:
    data = HierarchicalData(
        x=nodes,
        ast_edge_index=structure_or_tensors["ast_edge_index"],
        ast_lp_index=structure_or_tensors["ast_lp_index"],
        root_mask=structure_or_tensors["root_mask"],
        lp_edge_index=structure_or_tensors["lp_edge_index"],
        num_lp=torch.tensor([int(structure_or_tensors["num_lp_nodes"])]),
        question=question.reshape(1, -1),
        sql=sql.reshape(1, -1),
    )
    data.num_nodes = nodes.size(0)
    if label is not None:
        data.y = torch.tensor([label], dtype=torch.float)
    return data
