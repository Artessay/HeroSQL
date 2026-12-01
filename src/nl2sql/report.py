"""Difficulty-aware summaries and reports for NL2SQL execution accuracy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.nl2sql.scoring import ScoredPrediction


_STANDARD_DIFFICULTY_ORDER = ("simple", "moderate", "challenging")


@dataclass(frozen=True, slots=True)
class DifficultySummary:
    difficulty: str
    total: int
    correct: int
    execution_errors: int
    gold_execution_errors: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def accuracy_percent(self) -> float:
        return self.accuracy * 100.0

    def to_dict(self) -> dict[str, int | float | str]:
        return {
            "difficulty": self.difficulty,
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "accuracy_percent": self.accuracy_percent,
            "execution_errors": self.execution_errors,
            "gold_execution_errors": self.gold_execution_errors,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    total: int
    correct: int
    execution_errors: int
    gold_execution_errors: int
    by_difficulty: tuple[DifficultySummary, ...]

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    @property
    def accuracy_percent(self) -> float:
        return self.accuracy * 100.0

    def for_difficulty(self, difficulty: str) -> DifficultySummary:
        normalized = difficulty.strip().lower()
        for item in self.by_difficulty:
            if item.difficulty == normalized:
                return item
        raise KeyError(f"difficulty is not present in this evaluation: {difficulty!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "accuracy_percent": self.accuracy_percent,
            "execution_errors": self.execution_errors,
            "gold_execution_errors": self.gold_execution_errors,
            "by_difficulty": {
                item.difficulty: item.to_dict() for item in self.by_difficulty
            },
        }


def aggregate_scores(scores: Iterable[ScoredPrediction]) -> EvaluationSummary:
    """Aggregate using the difficulty annotation carried by each actual item."""

    records = tuple(scores)
    grouped: dict[str, list[ScoredPrediction]] = {}
    for record in records:
        difficulty = record.difficulty.strip().lower() or "unknown"
        grouped.setdefault(difficulty, []).append(record)

    ordered_difficulties = [name for name in _STANDARD_DIFFICULTY_ORDER if name in grouped]
    ordered_difficulties.extend(sorted(set(grouped) - set(ordered_difficulties)))
    difficulty_summaries = tuple(
        _summarize_group(difficulty, grouped[difficulty])
        for difficulty in ordered_difficulties
    )
    return EvaluationSummary(
        total=len(records),
        correct=sum(record.correct for record in records),
        execution_errors=sum(record.prediction_execution_error is not None for record in records),
        gold_execution_errors=sum(record.gold_execution_error is not None for record in records),
        by_difficulty=difficulty_summaries,
    )


def render_markdown_report(
    summary: EvaluationSummary,
    *,
    title: str = "NL2SQL execution accuracy",
) -> str:
    lines = [
        f"# {title}",
        "",
        "| Difficulty | Correct | Total | Accuracy | Execution errors | Gold errors |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary.by_difficulty:
        lines.append(
            f"| {item.difficulty} | {item.correct} | {item.total} | "
            f"{item.accuracy_percent:.2f}% | {item.execution_errors} | "
            f"{item.gold_execution_errors} |"
        )
    lines.append(
        f"| **Total** | **{summary.correct}** | **{summary.total}** | "
        f"**{summary.accuracy_percent:.2f}%** | **{summary.execution_errors}** | "
        f"**{summary.gold_execution_errors}** |"
    )
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ReportPaths:
    json_path: Path
    markdown_path: Path


def write_report(
    summary: EvaluationSummary,
    output_dir: str | Path,
    *,
    title: str = "NL2SQL execution accuracy",
    metadata: Mapping[str, Any] | None = None,
) -> ReportPaths:
    """Write machine-readable and human-readable summaries."""

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "summary.json"
    markdown_path = directory / "summary.md"

    payload = summary.to_dict()
    if metadata is not None:
        payload["metadata"] = dict(metadata)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown_report(summary, title=title),
        encoding="utf-8",
    )
    return ReportPaths(json_path=json_path, markdown_path=markdown_path)


def _summarize_group(
    difficulty: str,
    records: list[ScoredPrediction],
) -> DifficultySummary:
    return DifficultySummary(
        difficulty=difficulty,
        total=len(records),
        correct=sum(record.correct for record in records),
        execution_errors=sum(record.prediction_execution_error is not None for record in records),
        gold_execution_errors=sum(record.gold_execution_error is not None for record in records),
    )
