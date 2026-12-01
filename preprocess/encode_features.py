"""Pre-compute context-guided embeddings of the hierarchical SQL representation.

For every sample of ``data/processed/{dataset}-{mode}-*`` this encodes, with
the frozen embedding model and the schema KV cache,

* the question conditioned on the database schema,
* the SQL query conditioned on the schema,
* every AST node of every logical-plan node conditioned on the schema and the
  full SQL query,

and writes them to ``data/features/{embedding model}/{dataset}-{mode}.pt``.

Example::

    python preprocess/encode_features.py \
        --embedding-model /data/Qwen/Qwen3-Embedding-0.6B \
        --splits aug:train aug:dev bird:dev spider:dev ehr:dev spider2:dev
"""

import argparse
import json
import logging

import torch

from src.dataset.feature_store import FeatureStore, build_feature_store, feature_path, save_feature_store
from src.dataset.repository import TripleStreamRepository
from src.model.context_encoder import ContextGuidedEncoder
from src.utils import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["aug:train", "aug:dev", "bird:dev", "spider:dev", "ehr:dev", "spider2:dev"],
        help="dataset:mode pairs",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--schema-cache-size", type=int, default=8)
    parser.add_argument("--max-schema-tokens", type=int, default=4096)
    parser.add_argument("--max-chunk-tokens", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-reuse",
        dest="reuse",
        action="store_false",
        help="Do not copy features of samples already encoded in earlier splits",
    )
    parser.add_argument("--limit", type=int, default=None, help="Debug: encode the first N samples only")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    seed_everything(2025)
    torch.set_grad_enabled(False)

    encoder = ContextGuidedEncoder(
        args.embedding_model,
        device=args.device,
        schema_cache_size=args.schema_cache_size,
        max_schema_tokens=args.max_schema_tokens,
        max_chunk_tokens=args.max_chunk_tokens,
    )
    print(json.dumps(encoder.describe(), indent=2, default=str))

    reuse: list[FeatureStore] = []
    for split in args.splits:
        dataset_name, mode = split.split(":")
        path = feature_path(args.embedding_model, dataset_name, mode)
        if args.limit is not None:
            path = path.with_name(f"{path.stem}-limit{args.limit}.pt")
        if path.exists() and not args.overwrite:
            print(f"[skip] {path} exists")
            reuse.append(FeatureStore.load(path))
            continue
        examples = TripleStreamRepository(dataset_name, mode).load()
        if args.limit is not None:
            examples = examples[: args.limit]
        encoder.cache_hits = encoder.cache_misses = 0
        store = build_feature_store(
            encoder,
            examples,
            description=f"{dataset_name}-{mode}",
            reuse=reuse if args.reuse else (),
        )
        save_feature_store(store, path)
        reuse.append(FeatureStore.load(path))
        meta = store["meta"]
        print(json.dumps({
            "path": str(path),
            "examples": meta["num_examples"],
            "reused": meta["num_reused"],
            "nodes": int(store["nodes"].size(0)),
            "seconds": round(meta["encoding_seconds"], 1),
            "schema_cache_hits": meta["schema_cache_hits"],
            "schema_cache_misses": meta["schema_cache_misses"],
        }))


if __name__ == "__main__":
    main()
