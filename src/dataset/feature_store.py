"""Pre-computed context-guided embeddings of the hierarchical representation.

The embedding model is frozen, so the embeddings of the question, the SQL
query and every AST node are computed once (with the schema KV cache of
:class:`src.model.context_encoder.ContextGuidedEncoder`) and stored per
``(embedding model, dataset, split)``.  Training and inference of the nested
message passing network then read these features instead of re-running the
embedding model.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Sequence

import torch
from tqdm import tqdm

from src.dataset.hierarchy import HierarchicalStructure, build_hierarchy, make_hierarchical_data
from src.dataset.repository import TripleStreamExample


FEATURE_ROOT = Path("data/features")
FEATURE_FORMAT_VERSION = 1
STORAGE_DTYPE = torch.bfloat16


def embedding_model_key(embedding_model_name: str) -> str:
    return str(embedding_model_name).rstrip("/").split("/")[-1]


def feature_path(embedding_model_name: str, dataset_name: str, mode: str) -> Path:
    return FEATURE_ROOT / embedding_model_key(embedding_model_name) / f"{dataset_name}-{mode}.pt"


def encode_example(encoder, example: TripleStreamExample) -> tuple[HierarchicalStructure, dict]:
    structure = build_hierarchy(example.graph)
    encoded = encoder.encode(
        example.schema_text,
        example.question_text,
        example.sql_text,
        structure.node_texts,
    )
    return structure, encoded


def build_feature_store(
    encoder,
    examples: Sequence[TripleStreamExample],
    *,
    description: str = "Encoding",
    reuse: Sequence["FeatureStore"] = (),
) -> dict:
    """Encode examples (grouped by schema to maximize KV-cache reuse).

    Samples already encoded in one of the ``reuse`` stores (same ``sample_id``
    and the same hierarchical structure) are copied instead of re-encoded.
    """
    order = sorted(range(len(examples)), key=lambda index: examples[index].schema_text)
    results: list[tuple[HierarchicalStructure, dict] | None] = [None] * len(examples)
    reused = 0
    started = time.perf_counter()
    for index in tqdm(order, desc=description):
        example = examples[index]
        cached = _reuse_example(example, reuse)
        if cached is not None:
            results[index] = cached
            reused += 1
        else:
            results[index] = encode_example(encoder, example)
    elapsed = time.perf_counter() - started

    store = _pack(examples, results)
    store["meta"] = {
        "format_version": FEATURE_FORMAT_VERSION,
        "encoder": encoder.describe(),
        "num_examples": len(examples),
        "num_reused": reused,
        "encoding_seconds": elapsed,
        "schema_cache_hits": encoder.cache_hits,
        "schema_cache_misses": encoder.cache_misses,
    }
    return store


def _reuse_example(example: TripleStreamExample, stores: Sequence["FeatureStore"]):
    for store in stores:
        if example.sample_id not in store:
            continue
        structure = build_hierarchy(example.graph)
        data = store.get(example.sample_id)
        if data.x.size(0) != len(structure.node_texts) or not torch.equal(
            data.ast_edge_index, structure.ast_edge_index
        ):
            continue
        return structure, {"question": data.question[0], "sql": data.sql[0], "nodes": data.x}
    return None


def _pack(examples, results) -> dict:
    sample_ids, questions, sqls, nodes = [], [], [], []
    ast_lp_index, root_mask, ast_edges, lp_edges, num_lp = [], [], [], [], []
    node_offsets, ast_edge_offsets, lp_edge_offsets = [0], [0], [0]
    for example, (structure, encoded) in zip(examples, results):
        sample_ids.append(example.sample_id)
        questions.append(encoded["question"])
        sqls.append(encoded["sql"])
        nodes.append(encoded["nodes"].to(STORAGE_DTYPE))
        ast_lp_index.append(structure.ast_lp_index)
        root_mask.append(structure.root_mask)
        ast_edges.append(structure.ast_edge_index)
        lp_edges.append(structure.lp_edge_index)
        num_lp.append(structure.num_lp_nodes)
        node_offsets.append(node_offsets[-1] + encoded["nodes"].size(0))
        ast_edge_offsets.append(ast_edge_offsets[-1] + structure.ast_edge_index.size(1))
        lp_edge_offsets.append(lp_edge_offsets[-1] + structure.lp_edge_index.size(1))
    return {
        "sample_ids": sample_ids,
        "question": torch.stack(questions).to(STORAGE_DTYPE),
        "sql": torch.stack(sqls).to(STORAGE_DTYPE),
        "nodes": torch.cat(nodes) if nodes else torch.empty((0, 0), dtype=STORAGE_DTYPE),
        "node_offsets": torch.tensor(node_offsets, dtype=torch.long),
        "ast_lp_index": torch.cat(ast_lp_index) if ast_lp_index else torch.empty(0, dtype=torch.long),
        "root_mask": torch.cat(root_mask) if root_mask else torch.empty(0, dtype=torch.bool),
        "ast_edges": torch.cat(ast_edges, dim=1) if ast_edges else torch.empty((2, 0), dtype=torch.long),
        "ast_edge_offsets": torch.tensor(ast_edge_offsets, dtype=torch.long),
        "lp_edges": torch.cat(lp_edges, dim=1) if lp_edges else torch.empty((2, 0), dtype=torch.long),
        "lp_edge_offsets": torch.tensor(lp_edge_offsets, dtype=torch.long),
        "num_lp": torch.tensor(num_lp, dtype=torch.long),
    }


def save_feature_store(store: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(store, temporary)
    temporary.replace(path)


class FeatureStore:
    """Random access to the per-sample tensors of a saved feature store."""

    def __init__(self, store: dict):
        if store.get("meta", {}).get("format_version") != FEATURE_FORMAT_VERSION:
            raise ValueError("Unsupported feature store version; re-run preprocess/encode_features.py")
        self.store = store
        self.index = {sample_id: position for position, sample_id in enumerate(store["sample_ids"])}

    @classmethod
    def load(cls, path: Path) -> "FeatureStore":
        if not path.is_file():
            raise FileNotFoundError(
                f"Feature store {path} not found; build it with preprocess/encode_features.py"
            )
        return cls(torch.load(path, map_location="cpu", weights_only=True, mmap=True))

    @property
    def meta(self) -> dict:
        return self.store["meta"]

    def __contains__(self, sample_id: str) -> bool:
        return sample_id in self.index

    def missing(self, sample_ids: Iterable[str]) -> list[str]:
        return [sample_id for sample_id in sample_ids if sample_id not in self.index]

    def get(self, sample_id: str, label: int | None = None):
        position = self.index[sample_id]
        store = self.store
        start, end = store["node_offsets"][position].item(), store["node_offsets"][position + 1].item()
        ast_start, ast_end = (
            store["ast_edge_offsets"][position].item(),
            store["ast_edge_offsets"][position + 1].item(),
        )
        lp_start, lp_end = (
            store["lp_edge_offsets"][position].item(),
            store["lp_edge_offsets"][position + 1].item(),
        )
        structure = {
            "ast_edge_index": store["ast_edges"][:, ast_start:ast_end].clone(),
            "ast_lp_index": store["ast_lp_index"][start:end].clone(),
            "root_mask": store["root_mask"][start:end].clone(),
            "lp_edge_index": store["lp_edges"][:, lp_start:lp_end].clone(),
            "num_lp_nodes": int(store["num_lp"][position]),
        }
        return make_hierarchical_data(
            structure,
            question=store["question"][position].float(),
            sql=store["sql"][position].float(),
            nodes=store["nodes"][start:end].float(),
            label=label,
        )
