"""Execution accuracy scoring for BIRD NL2SQL predictions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

from src.nl2sql.dataset import BirdEvaluationTarget, QuestionId
from src.nl2sql.executor import ExecutionResult, ReadOnlySQLiteExecutor


class ComparatorMode(str, Enum):
    """Supported execution-result comparison policies."""

    ROW_COUNT_THEN_SET = "row_count_then_set"
    LEGACY_SET = "legacy_set"


SUPPORTED_COMPARATORS = tuple(mode.value for mode in ComparatorMode)


_COMPARATOR_METADATA: dict[ComparatorMode, dict[str, Any]] = {
    ComparatorMode.ROW_COUNT_THEN_SET: {
        "mode": ComparatorMode.ROW_COUNT_THEN_SET.value,
        "name": "row_count_then_set_equality",
        "legacy_compatible": False,
        "row_order": "ignored",
        "duplicate_multiplicity": "partially_guarded_by_row_count",
        "column_order": "preserved",
        "rule": "len(predicted_rows) == len(gold_rows) and set(predicted_rows) == set(gold_rows)",
    },
    ComparatorMode.LEGACY_SET: {
        "mode": ComparatorMode.LEGACY_SET.value,
        "name": "legacy_set_equality",
        "legacy_compatible": True,
        "row_order": "ignored",
        "duplicate_multiplicity": "ignored",
        "column_order": "preserved",
        "rule": "set(predicted_rows) == set(gold_rows)",
    },
}


def comparator_metadata(comparator: ComparatorMode | str) -> dict[str, Any]:
    """Return a fresh, JSON-safe description of a comparison policy."""

    mode = ComparatorMode(comparator)
    return dict(_COMPARATOR_METADATA[mode])


def result_sets_equal(
    predicted_rows: Sequence[tuple[Any, ...]],
    gold_rows: Sequence[tuple[Any, ...]],
    *,
    comparator: ComparatorMode | str = ComparatorMode.ROW_COUNT_THEN_SET,
) -> bool:
    """Compare query results with the selected set semantics.

    ``row_count_then_set`` is the safe-v1 default: checking length first catches
    some duplicate-count differences, but does not compare full multisets.
    ``legacy_set`` reproduces the historical evaluator's pure-set behavior.
    Row ordering is ignored in both modes.
    """

    mode = ComparatorMode(comparator)
    if mode is ComparatorMode.ROW_COUNT_THEN_SET and len(predicted_rows) != len(gold_rows):
        return False
    return set(predicted_rows) == set(gold_rows)


@dataclass(frozen=True, slots=True)
class ScoredPrediction:
    example_id: str
    question_id: QuestionId
    source_index: int
    db_id: str
    difficulty: str
    predicted_sql: str
    correct: bool
    prediction_execution_error: str | None
    prediction_error_type: str | None
    gold_execution_error: str | None
    gold_error_type: str | None
    predicted_row_count: int | None
    gold_row_count: int | None

    @property
    def execution_error(self) -> str | None:
        """Backward-friendly alias for a prediction execution error."""

        return self.prediction_execution_error

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "question_id": self.question_id,
            "source_index": self.source_index,
            "db_id": self.db_id,
            "difficulty": self.difficulty,
            "predicted_sql": self.predicted_sql,
            "correct": self.correct,
            "prediction_execution_error": self.prediction_execution_error,
            "prediction_error_type": self.prediction_error_type,
            "gold_execution_error": self.gold_execution_error,
            "gold_error_type": self.gold_error_type,
            "predicted_row_count": self.predicted_row_count,
            "gold_row_count": self.gold_row_count,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScoredPrediction":
        """Restore a scored row from append-only runner output."""

        return cls(
            example_id=str(value["example_id"]),
            question_id=value["question_id"],
            source_index=int(value["source_index"]),
            db_id=str(value["db_id"]),
            difficulty=str(value["difficulty"]),
            predicted_sql=str(value.get("predicted_sql", "")),
            correct=value.get("correct") is True,
            prediction_execution_error=_optional_text(value.get("prediction_execution_error")),
            prediction_error_type=_optional_text(value.get("prediction_error_type")),
            gold_execution_error=_optional_text(value.get("gold_execution_error")),
            gold_error_type=_optional_text(value.get("gold_error_type")),
            predicted_row_count=_optional_int(value.get("predicted_row_count")),
            gold_row_count=_optional_int(value.get("gold_row_count")),
        )


class BirdExecutionScorer:
    """Score predictions and cache repeated execution of the same gold SQL."""

    def __init__(
        self,
        executor: ReadOnlySQLiteExecutor | None = None,
        *,
        comparator: ComparatorMode | str = ComparatorMode.ROW_COUNT_THEN_SET,
    ) -> None:
        self.executor = executor or ReadOnlySQLiteExecutor()
        self.comparator = ComparatorMode(comparator)
        self._gold_cache: dict[tuple[str, str], ExecutionResult] = {}

    @property
    def comparator_metadata(self) -> dict[str, Any]:
        return comparator_metadata(self.comparator)

    def score(self, target: BirdEvaluationTarget, predicted_sql: str) -> ScoredPrediction:
        prediction_result = self.executor.execute(target.db_path, predicted_sql)
        gold_result = self._gold_result(target)
        correct = bool(
            prediction_result.ok
            and gold_result.ok
            and result_sets_equal(
                prediction_result.rows or (),
                gold_result.rows or (),
                comparator=self.comparator,
            )
        )
        return ScoredPrediction(
            example_id=target.example_id,
            question_id=target.question_id,
            source_index=target.source_index,
            db_id=target.db_id,
            difficulty=target.difficulty,
            predicted_sql=predicted_sql,
            correct=correct,
            prediction_execution_error=prediction_result.error,
            prediction_error_type=prediction_result.error_type,
            gold_execution_error=gold_result.error,
            gold_error_type=gold_result.error_type,
            predicted_row_count=prediction_result.row_count,
            gold_row_count=gold_result.row_count,
        )

    def score_many(
        self,
        target_predictions: Iterable[tuple[BirdEvaluationTarget, str]],
    ) -> tuple[ScoredPrediction, ...]:
        return tuple(self.score(target, prediction) for target, prediction in target_predictions)

    def _gold_result(self, target: BirdEvaluationTarget) -> ExecutionResult:
        cache_key = (target.db_path, target.gold_sql)
        if cache_key not in self._gold_cache:
            self._gold_cache[cache_key] = self.executor.execute(target.db_path, target.gold_sql)
        return self._gold_cache[cache_key]


def score_prediction(
    target: BirdEvaluationTarget,
    predicted_sql: str,
    *,
    executor: ReadOnlySQLiteExecutor | None = None,
    comparator: ComparatorMode | str = ComparatorMode.ROW_COUNT_THEN_SET,
) -> ScoredPrediction:
    """Convenience wrapper for scoring one prediction."""

    return BirdExecutionScorer(executor, comparator=comparator).score(target, predicted_sql)


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
