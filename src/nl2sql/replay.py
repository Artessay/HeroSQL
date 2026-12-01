"""Freeze first-pass predictions for paired correction experiments.

Only initial SQL and generation metadata cross into the agent. Stored scores,
gold SQL, final corrections and verifier decisions are deliberately discarded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.nl2sql.dataset import BirdDataset


@dataclass(frozen=True)
class InitialPrediction:
    sql: str
    error: str | None
    metadata: dict[str, Any]


class InitialPredictionCache:
    def __init__(self, path: str | Path, dataset: BirdDataset):
        path = Path(path).resolve()
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if manifest["dataset"]["data_sha256"] != dataset.data_sha256:
            raise ValueError("initial predictions were generated from a different dataset")
        content = path.read_bytes()
        self.metadata = {
            "path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
            "source_run_signature": manifest["run_signature"],
            "source_llm": manifest["llm"],
            "source_schema": manifest["schema"],
            "database_file_sha256": manifest["dataset"]["database_file_sha256"],
        }
        expected = {example.example_id: example for example in dataset.examples}
        self.predictions = {}
        seen = set()
        for line in content.splitlines():
            row = json.loads(line)
            example_id = row["example_id"]
            if example_id in seen:
                raise ValueError(f"duplicate initial prediction: {example_id}")
            seen.add(example_id)
            if example_id not in expected:
                continue
            example = expected[example_id]
            if (row["question_id"], row["source_index"], row["db_id"]) != (
                example.question_id, example.source_index, example.db_id,
            ):
                raise ValueError(f"initial prediction identity mismatch: {example_id}")
            steps = [step for step in row["agent"]["trace"] if step["phase"] == "generate"]
            if len(steps) != 1:
                raise ValueError(f"expected one initial generation: {example_id}")
            generation = steps[0]
            sql = row["agent"]["initial_sql"]
            if not isinstance(sql, str) or sql != generation["sql"]:
                raise ValueError(f"inconsistent initial SQL: {example_id}")
            details = generation.get("details", {})
            error = details.get("error")
            if generation["outcome"] == "error" or details.get("llm", {}).get("finish_reason") == "length":
                sql = ""
                error = error or "source generation failed or was truncated"
            self.predictions[example_id] = InitialPrediction(sql, error, {
                "replayed": True, "source_sha256": self.metadata["sha256"],
                "source_run_signature": self.metadata["source_run_signature"],
            })
        missing = set(expected) - self.predictions.keys()
        if missing:
            raise ValueError(f"initial prediction cache is incomplete: {sorted(missing)[:3]}")

    def validate_databases(self, database_hashes: dict[str, str]) -> None:
        previous = self.metadata["database_file_sha256"]
        if any(previous.get(name) != digest for name, digest in database_hashes.items()):
            raise ValueError("initial predictions were generated against different database contents")
