"""Rescore saved runs with one gold source and measure paired correction effects.

This is an offline evaluator: no scores, targets, or saved verdicts are sent to
an agent. Historical predictions and manifests are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.nl2sql.dataset import load_bird_dataset
from src.nl2sql.executor import ReadOnlySQLiteExecutor
from src.nl2sql.runner import _database_snapshot_metadata
from src.nl2sql.scoring import SUPPORTED_COMPARATORS, result_sets_equal


def analyze(args: argparse.Namespace) -> dict:
    dataset = load_bird_dataset(args.data_path, args.database_root, gold_sql_path=args.gold_sql_path)
    database_hashes = _database_snapshot_metadata(dataset)["database_file_sha256"]
    runs = {}
    sources = {}
    for directory in args.run_dir:
        path = Path(directory).resolve() / "predictions.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        indexed = {row["source_index"]: row for row in records}
        if len(indexed) != len(records):
            raise ValueError(f"duplicate source indices: {path}")
        name = f"{path.parent.parent.name}/{path.parent.name}"
        if name in runs:
            raise ValueError(f"duplicate run name: {name}")
        manifest_path = path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if manifest["dataset"]["data_sha256"] != dataset.data_sha256:
            raise ValueError(f"dataset content differs: {path}")
        old_hashes = manifest["dataset"]["database_file_sha256"]
        if any(database_hashes.get(name) != digest for name, digest in old_hashes.items()):
            raise ValueError(f"database content differs: {path}")
        for index, row in indexed.items():
            if not 0 <= index < len(dataset):
                raise ValueError(f"invalid source index: {path}: {index}")
            example = dataset.examples[index]
            if row["question_id"] != example.question_id or row["db_id"] != example.db_id:
                raise ValueError(f"unaligned prediction: {path}: {index}")
        runs[name] = indexed
        sources[name] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_run_signature": manifest["run_signature"],
        }

    executor = ReadOnlySQLiteExecutor(timeout_seconds=args.query_timeout)

    def evaluate(index: int) -> dict:
        target = dataset.targets[index]
        gold = executor.execute(target.db_path, target.gold_sql)
        cache = {}

        def score(sql: str) -> dict:
            if sql not in cache:
                result = executor.execute(target.db_path, sql)
                cache[sql] = {
                    "correct": bool(gold.ok and result.ok and result_sets_equal(
                        result.rows or (), gold.rows or (), comparator=args.comparator,
                    )),
                    "error_type": result.error_type,
                }
            return cache[sql]

        cases = {}
        for name, records in runs.items():
            if index not in records:
                continue
            row = records[index]
            agent = row["agent"]
            check = next((step for step in agent["trace"]
                          if step["phase"] == "check" and step["round_index"] == 0), {})
            initial = score(agent["initial_sql"])
            final = score(agent["sql"])
            candidates = [score(step["sql"]) for step in agent["trace"]
                          if step["phase"] == "correct" and step["sql"]]
            cases[name] = {
                "initial": initial,
                "final": final,
                "historical_correct": row["score"]["correct"],
                "selected_source": agent["selected_source"],
                "initial_decision": check.get("outcome", "unchecked"),
                "initial_status": check.get("details", {}).get("status"),
                "initial_score": check.get("details", {}).get("score"),
                "has_correct_correction": any(candidate["correct"] for candidate in candidates),
                "provider": row.get("inference_backend", {}).get("provider", "unspecified"),
            }
        return {"source_index": index, "question_id": target.question_id,
                "db_id": target.db_id, "gold_error_type": gold.error_type, "runs": cases}

    indices = sorted(set().union(*(set(records) for records in runs.values())))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.output_dir / "cases.jsonl"
    # Refuse to overwrite an earlier analysis while it may still be useful.
    summaries = {name: Counter() for name in runs}
    decisions = {name: Counter() for name in runs}
    providers = {name: Counter() for name in runs}
    with cases_path.open("x") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for position, case in enumerate(pool.map(evaluate, indices), 1):
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
            stream.flush()
            for name, row in case["runs"].items():
                summary = summaries[name]
                before, after = row["initial"]["correct"], row["final"]["correct"]
                summary.update({
                    "total": 1, "initial_correct": before, "final_correct": after,
                    "fixed": not before and after, "harmed": before and not after,
                    "selected_corrections": row["selected_source"] == "correction",
                    "missed_correct_correction": row["has_correct_correction"] and not after,
                    "rescoring_changed": after != row["historical_correct"],
                    "gold_errors": case["gold_error_type"] is not None,
                    "final_execution_errors": row["final"]["error_type"] is not None,
                })
                decisions[name][f"{row['initial_decision']}/{'correct' if before else 'wrong'}"] += 1
                providers[name][row["provider"]] += 1
            if position % 100 == 0 or position == len(indices):
                print(f"Rescored {position}/{len(indices)}", flush=True)
    report = {
        "dataset_sha256": dataset.data_sha256,
        "database_file_sha256": database_hashes,
        "gold_source": dataset.gold_sql_path or "dataset.SQL",
        "gold_sha256": dataset.gold_sql_sha256 or dataset.data_sha256,
        "comparator": args.comparator, "query_timeout": args.query_timeout,
        "sources": sources,
        "runs": {name: {**summary, "net_gain": summary["fixed"] - summary["harmed"],
                         "initial_decisions": dict(decisions[name]), "providers": dict(providers[name])}
                 for name, summary in summaries.items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--data-path", default="data/bird/dev/dev.json")
    parser.add_argument("--database-root", default="data/bird/dev/dev_databases")
    parser.add_argument("--gold-sql-path")
    parser.add_argument("--comparator", choices=SUPPORTED_COMPARATORS, default="legacy_set")
    parser.add_argument("--query-timeout", type=float, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args)["runs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
