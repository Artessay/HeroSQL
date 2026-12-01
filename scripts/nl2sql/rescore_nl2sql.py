"""Refresh complete saved runs against dev.json without changing inference artifacts.

Writes authoritative scores.jsonl and replaces summary.json / summary.md in each
explicitly selected run. Original predictions (including historical scores) and
manifests remain byte-for-byte unchanged. No model or verifier is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from src.nl2sql.dataset import load_bird_dataset
from src.nl2sql.executor import ReadOnlySQLiteExecutor
from src.nl2sql.report import aggregate_scores, write_report
from src.nl2sql.runner import _database_snapshot_metadata, _gold_source_metadata
from src.nl2sql.scoring import BirdExecutionScorer, comparator_metadata


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rescore(args: argparse.Namespace) -> dict:
    dataset = load_bird_dataset(args.data_path, args.database_root)
    databases = _database_snapshot_metadata(dataset)
    gold = _gold_source_metadata(dataset, data_sha256=dataset.data_sha256)
    runs = {}
    original_hashes = {}
    for directory in args.run_dir:
        directory = Path(directory).resolve()
        if directory in runs:
            raise ValueError(f"duplicate run directory: {directory}")
        manifest_path = directory / "manifest.json"
        prediction_path = directory / "predictions.jsonl"
        manifest = json.loads(manifest_path.read_text())
        if manifest["dataset"]["data_sha256"] != dataset.data_sha256:
            raise ValueError(f"dataset fingerprint differs: {directory}")
        if manifest["dataset"]["database_file_sha256"] != databases["database_file_sha256"]:
            raise ValueError(f"database fingerprints differ: {directory}")
        records = [json.loads(line) for line in prediction_path.read_text().splitlines() if line.strip()]
        indexed = {row["source_index"]: row for row in records}
        if len(records) != len(dataset) or set(indexed) != set(range(len(dataset))):
            raise ValueError(f"run must contain each dataset example exactly once: {directory}")
        for index, row in indexed.items():
            example = dataset.examples[index]
            if any(row[key] != getattr(example, key) for key in ("example_id", "question_id", "db_id")):
                raise ValueError(f"prediction identity mismatch: {directory}: {index}")
            if not all(isinstance(row["agent"][key], str) for key in ("sql", "initial_sql")):
                raise ValueError(f"invalid saved SQL: {directory}: {index}")
        runs[directory] = indexed
        for path in (manifest_path, prediction_path, directory / "summary.json", directory / "summary.md"):
            original_hashes[path] = digest(path)

    def evaluate(index: int) -> dict:
        scorer = BirdExecutionScorer(
            ReadOnlySQLiteExecutor(timeout_seconds=args.query_timeout), comparator="legacy_set",
        )
        cache = {}

        def score(sql: str):
            if sql not in cache:
                cache[sql] = scorer.score(dataset.targets[index], sql)
            return cache[sql]

        return {
            directory: (score(rows[index]["agent"]["initial_sql"]), score(rows[index]["agent"]["sql"]))
            for directory, rows in runs.items()
        }

    outcomes = {directory: [] for directory in runs}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for position, case in enumerate(pool.map(evaluate, range(len(dataset))), 1):
            for directory, pair in case.items():
                outcomes[directory].append(pair)
            if position % 100 == 0 or position == len(dataset):
                print(f"Rescored {position}/{len(dataset)} examples across {len(runs)} runs", flush=True)

    # Stage every report before publishing any changes.
    report = {}
    with TemporaryDirectory(prefix="nl2sql-rescore-") as temporary:
        staged = []
        for number, (directory, pairs) in enumerate(outcomes.items()):
            staging = Path(temporary) / str(number)
            staging.mkdir()
            summary = aggregate_scores(final for _, final in pairs)
            old = json.loads((directory / "summary.json").read_text())
            metadata = dict(old.get("metadata", {}))
            metadata.setdefault("original_evaluation", {
                "gold": metadata.get("gold"),
                "comparator": metadata.get("comparator"),
                "executor": json.loads((directory / "manifest.json").read_text())["executor"],
                "correct": old["correct"], "total": old["total"],
                "summary_sha256": original_hashes[directory / "summary.json"],
            })
            paired = {
                "initial_correct": sum(initial.correct for initial, _ in pairs),
                "final_correct": summary.correct,
                "fixed": sum(not initial.correct and final.correct for initial, final in pairs),
                "harmed": sum(initial.correct and not final.correct for initial, final in pairs),
            }
            paired["net_gain"] = paired["fixed"] - paired["harmed"]
            with (staging / "scores.jsonl").open("w") as stream:
                for initial, final in pairs:
                    # SQL text is already stored in the immutable prediction artifact.
                    row = {
                        "source_index": final.source_index,
                        "initial_score": {k: v for k, v in initial.to_dict().items() if k != "predicted_sql"},
                        "score": {k: v for k, v in final.to_dict().items() if k != "predicted_sql"},
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            metadata.update({
                "gold": gold, "comparator": comparator_metadata("legacy_set"),
                "rescored_at": datetime.now(timezone.utc).isoformat(),
                "scores": "scores.jsonl", "scores_sha256": digest(staging / "scores.jsonl"),
                "rescore": {
                    "query_timeout_seconds": args.query_timeout,
                    "database_file_sha256": databases["database_file_sha256"],
                    "predictions_sha256": original_hashes[directory / "predictions.jsonl"],
                    "manifest_sha256": original_hashes[directory / "manifest.json"],
                    "script_sha256": digest(Path(__file__)),
                    "note": "scores.jsonl supplies current scores. Predictions and manifests retain original generation-time scores and settings.",
                },
                "paired": paired,
            })
            write_report(summary, staging, title=f"{directory.name} — dev.json SQL", metadata=metadata)
            with (staging / "summary.md").open("a") as stream:
                stream.write(
                    f"\nGold: `dev.json` field `SQL`; comparator: `legacy_set`; SQL timeout: {args.query_timeout:g} s.\n"
                    "\nCurrent per-example scores: [scores.jsonl](scores.jsonl). Original predictions and manifests are unchanged.\n"
                )
            staged.append((staging, directory))
            report[str(directory)] = {"old_correct": old["correct"], **summary.to_dict(), "paired": paired}

        for path, expected in original_hashes.items():
            if digest(path) != expected:
                raise RuntimeError(f"input changed during rescoring: {path}")
        for staging, directory in staged:
            for name in ("scores.jsonl", "summary.json", "summary.md"):
                # Use a sibling temporary file for atomic replacement across filesystems.
                target = directory / name
                pending = directory / f".{name}.rescore-tmp"
                with pending.open("xb") as stream:
                    stream.write((staging / name).read_bytes())
                pending.replace(target)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--data-path", default="data/bird/dev/dev.json")
    parser.add_argument("--database-root", default="data/bird/dev/dev_databases")
    parser.add_argument("--query-timeout", type=float, default=30)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name, summary in rescore(args).items():
        print(f"{name}: {summary['old_correct']} -> {summary['correct']}/{summary['total']} ({summary['accuracy_percent']:.2f}%)")


if __name__ == "__main__":
    main()
