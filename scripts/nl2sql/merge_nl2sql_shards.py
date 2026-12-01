"""Merge sharded NL2SQL runs of one strategy into a single run directory.

Each shard is a complete, resumable run (``manifest.json`` + ``predictions.jsonl``)
over a subset of the source indices, produced with the same configuration. The
merged directory contains every example exactly once, in source order:

* ``predictions.jsonl``: the shard records, unchanged;
* ``manifest.json``: the first shard's manifest, with ``dataset.indices`` removed,
  the example list extended to all shards and ``merged_from`` listing every shard
  with the SHA-256 of its predictions and its ``run_signature``;
* ``summary.json`` / ``summary.md``: recomputed from the stored per-example scores.

Shards whose configuration differs in anything but the evaluated indices are
refused, so one merged run never mixes settings. The merged directory can be used
with ``--initial-predictions`` and ``scripts/nl2sql/analyze_nl2sql.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.nl2sql.report import aggregate_scores, write_report
from src.nl2sql.scoring import ScoredPrediction


# Manifest sections that must be identical across shards (the shard selection
# only changes dataset.indices / example_ids / total_examples and the signature).
_COMPARED_SECTIONS = (
    "agent", "llm", "hero", "schema", "executor", "prompts", "evaluation", "benchmark_profile", "initial_predictions",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hero_signature(manifest: dict) -> dict:
    """Hero settings and verifier identity, without the endpoint address."""

    hero = json.loads(json.dumps(manifest.get("hero") or {}))
    for key in ("url", "url_sha256"):
        hero.pop(key, None)
    identity = hero.get("identity")
    if isinstance(identity, dict):
        hero["identity"] = {"status": identity.get("status"), "metadata": identity.get("metadata")}
    return hero


def merge(shards: list[Path], output_dir: Path, expected: int | None) -> dict:
    if not shards:
        raise ValueError("no shards given")
    manifests = [json.loads((shard / "manifest.json").read_text()) for shard in shards]
    reference = manifests[0]
    for shard, manifest in zip(shards[1:], manifests[1:]):
        for section in _COMPARED_SECTIONS:
            left, right = reference.get(section), manifest.get(section)
            if section == "hero":
                left, right = _hero_signature(reference), _hero_signature(manifest)
            if section == "initial_predictions":
                left = (left or {}).get("sha256"), (left or {}).get("source_run_signature")
                right = (right or {}).get("sha256"), (right or {}).get("source_run_signature")
            if left != right:
                raise ValueError(f"shard configuration differs in {section!r}: {shard}")
        if manifest["dataset"]["data_sha256"] != reference["dataset"]["data_sha256"]:
            raise ValueError(f"shard dataset differs: {shard}")

    records = {}
    sources = []
    for shard in shards:
        predictions = shard / "predictions.jsonl"
        count = 0
        for line in predictions.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["example_id"] in records:
                raise ValueError(f"example evaluated in two shards: {record['example_id']}")
            records[record["example_id"]] = record
            count += 1
        manifest = json.loads((shard / "manifest.json").read_text())
        sources.append({
            "shard": shard.name,
            "records": count,
            "predictions_sha256": _sha256(predictions),
            "run_signature": manifest["run_signature"],
        })
        if count != len(manifest["dataset"]["example_ids"]):
            raise ValueError(f"shard is incomplete: {shard} ({count}/{len(manifest['dataset']['example_ids'])})")

    ordered = sorted(records.values(), key=lambda record: record["source_index"])
    if expected is not None and len(ordered) != expected:
        raise ValueError(f"expected {expected} examples, merged {len(ordered)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for record in ordered:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    merged = json.loads(json.dumps(reference))
    merged["dataset"]["indices"] = None
    merged["dataset"]["example_ids"] = [record["example_id"] for record in ordered]
    merged["dataset"]["total_examples"] = len(ordered)
    merged["merged_from"] = sources
    merged["merged_at"] = datetime.now(timezone.utc).isoformat()
    (output_dir / "manifest.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n")

    scores = tuple(ScoredPrediction.from_dict(record["score"]) for record in ordered)
    summary = aggregate_scores(scores)
    display = merged.get("agent", {}).get("display_method") or merged.get("agent", {}).get("strategy")
    write_report(
        summary,
        output_dir,
        title=f"NL2SQL execution accuracy ({display}, {merged.get('llm', {}).get('model', 'model')})",
        metadata={"merged_from": [source["shard"] for source in sources], "manifest": "manifest.json"},
    )
    print(f"{output_dir}: {summary.correct}/{summary.total} = {summary.accuracy_percent:.2f}%")
    return summary.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, help="Required total number of examples")
    args = parser.parse_args()
    merge(sorted(args.shards), args.output_dir, args.expected)


if __name__ == "__main__":
    main()
