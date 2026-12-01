"""Rebuild logical-plan graphs for already processed evaluation records.

The candidate SQL and labels are kept unchanged; only the plan graphs are
regenerated with the current sqlplan service, so that every logical-plan node
carries the abstract syntax tree of all of its attributes (``property_graphs``).
Previous artifacts are moved to ``data/processed/legacy/``.  Records whose plan
can no longer be generated are dropped and counted in the printed summary.
"""

import argparse
import concurrent.futures
import json
import logging
import shutil
from pathlib import Path

import torch
from tqdm import tqdm

from src.analyzer import LogicalAnalyzer
from src.dataset.sample_identity import with_record_identity


PROCESSED_DIR = Path("data/processed")
LEGACY_DIR = PROCESSED_DIR / "legacy"


def rebuild(name: str, mode: str, workers: int = 16) -> dict:
    eval_path = PROCESSED_DIR / f"{name}-{mode}-eval.json"
    plan_path = PROCESSED_DIR / f"{name}-{mode}-plan.pt"
    with open(eval_path, "r") as f:
        records = [with_record_identity(record) for record in json.load(f)]

    analyzer = LogicalAnalyzer()

    def plan(record):
        return analyzer.get_query_plan(record["db_path"], record["pred"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        plans = list(tqdm(pool.map(plan, records), total=len(records), desc=f"{name}-{mode}"))

    kept_records, kept_plans = [], []
    for record, graph in zip(records, plans):
        if graph is None:
            continue
        graph.sample_id = record["sample_id"]
        kept_records.append(record)
        kept_plans.append(graph)

    LEGACY_DIR.mkdir(parents=True, exist_ok=True)
    for path in (eval_path, plan_path):
        if path.exists() and not (LEGACY_DIR / path.name).exists():
            shutil.move(str(path), LEGACY_DIR / path.name)

    with open(eval_path, "w") as f:
        json.dump(kept_records, f, indent=4)
    torch.save(kept_plans, plan_path)

    summary = {
        "dataset": name,
        "mode": mode,
        "records": len(records),
        "kept": len(kept_records),
        "dropped_without_plan": len(records) - len(kept_records),
    }
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["bird", "spider", "ehr", "spider2", "ambrosia"])
    parser.add_argument("--modes", nargs="+", default=["train", "dev"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    for dataset in args.datasets:
        for mode in args.modes:
            if (PROCESSED_DIR / f"{dataset}-{mode}-eval.json").exists():
                rebuild(dataset, mode, args.workers)
