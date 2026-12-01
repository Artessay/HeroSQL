"""BIRD dataset loading with an explicit boundary around evaluation answers.

The object passed to an NL2SQL agent is :class:`BirdExample`.  It deliberately
does not contain the gold SQL (or the annotated difficulty).  Evaluation-only
fields live in :class:`BirdEvaluationTarget` and are joined by a stable key in
the runner/scorer layer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping


QuestionId = int | str
ExampleKey = tuple[int, QuestionId]


class BirdDatasetError(ValueError):
    """Raised when a BIRD dataset file violates the expected contract."""


@dataclass(frozen=True, slots=True)
class BirdExample:
    """LLM-safe BIRD input.

    Keep this type free of all evaluation answers.  In particular, do not add
    ``gold_sql``, ``SQL`` or difficulty annotations here; agents and prompt
    builders should accept this type rather than raw dataset dictionaries.
    """

    question_id: QuestionId
    source_index: int
    db_id: str
    question: str
    evidence: str
    db_path: str

    @property
    def key(self) -> ExampleKey:
        return (self.source_index, self.question_id)

    @property
    def example_id(self) -> str:
        return f"bird:{self.source_index}:{self.question_id}"

    def to_llm_payload(self) -> dict[str, str | int]:
        """Return the complete allow-listed payload available to an agent."""

        return {
            "question_id": self.question_id,
            "source_index": self.source_index,
            "db_id": self.db_id,
            "question": self.question,
            "evidence": self.evidence,
            "db_path": self.db_path,
        }


@dataclass(frozen=True, slots=True)
class BirdEvaluationTarget:
    """Scorer-only fields for one BIRD input."""

    question_id: QuestionId
    source_index: int
    db_id: str
    db_path: str
    gold_sql: str
    difficulty: str

    @property
    def key(self) -> ExampleKey:
        return (self.source_index, self.question_id)

    @property
    def example_id(self) -> str:
        return f"bird:{self.source_index}:{self.question_id}"


@dataclass(frozen=True, slots=True)
class BirdDataset:
    """Aligned agent inputs and scorer-only targets."""

    split: str
    data_path: str
    database_root: str
    data_sha256: str
    examples: tuple[BirdExample, ...]
    targets: tuple[BirdEvaluationTarget, ...]
    gold_sql_path: str | None = None
    gold_sql_sha256: str | None = None
    _targets_by_key: Mapping[ExampleKey, BirdEvaluationTarget] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if len(self.examples) != len(self.targets):
            raise BirdDatasetError("BIRD inputs and evaluation targets have different lengths")

        targets_by_key: dict[ExampleKey, BirdEvaluationTarget] = {}
        for example, target in zip(self.examples, self.targets, strict=True):
            if example.key != target.key:
                raise BirdDatasetError(
                    f"BIRD input/target alignment mismatch: {example.key!r} != {target.key!r}"
                )
            if example.db_id != target.db_id or example.db_path != target.db_path:
                raise BirdDatasetError(f"BIRD database alignment mismatch for {example.example_id}")
            if example.key in targets_by_key:
                raise BirdDatasetError(f"duplicate BIRD example key: {example.key!r}")
            targets_by_key[example.key] = target

        object.__setattr__(self, "_targets_by_key", MappingProxyType(targets_by_key))

    def __len__(self) -> int:
        return len(self.examples)

    def target_for(self, example: BirdExample) -> BirdEvaluationTarget:
        """Resolve an evaluation target without exposing it on the input."""

        try:
            return self._targets_by_key[example.key]
        except KeyError as error:
            raise KeyError(f"example is not part of this BIRD dataset: {example.example_id}") from error

    def evaluation_pairs(self) -> Iterator[tuple[BirdExample, BirdEvaluationTarget]]:
        """Iterate aligned pairs; this method belongs in scorer-side code only."""

        return iter(zip(self.examples, self.targets, strict=True))


def load_bird_dataset(
    data_path: str | Path | None = None,
    database_root: str | Path | None = None,
    *,
    gold_sql_path: str | Path | None = None,
    split: str = "dev",
    limit: int | None = None,
) -> BirdDataset:
    """Load BIRD records and split LLM-safe inputs from evaluation targets.

    Args:
        data_path: JSON file. Defaults to ``data/bird/<split>/<split>.json``.
        database_root: Directory containing ``<db_id>/<db_id>.sqlite``.
            When omitted it is inferred next to ``data_path``.
        gold_sql_path: Optional BIRD ``*.sql`` file containing one
            ``<gold SQL>\\t<db_id>`` record per JSON example.  When omitted,
            the ``SQL`` field in ``data_path`` remains the evaluation target.
        split: Dataset split name used for default paths and run metadata.
        limit: Optional deterministic prefix length, primarily for smoke tests.
    """

    if not isinstance(split, str) or not split.strip():
        raise BirdDatasetError("split must be a non-empty string")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise BirdDatasetError("limit must be a non-negative integer or None")

    resolved_data_path = Path(data_path or Path("data") / "bird" / split / f"{split}.json")
    resolved_data_path = resolved_data_path.expanduser().resolve()
    if not resolved_data_path.is_file():
        raise FileNotFoundError(f"BIRD dataset file does not exist: {resolved_data_path}")

    if database_root is None:
        resolved_database_root = resolved_data_path.parent / f"{split}_databases"
    else:
        resolved_database_root = Path(database_root)
    resolved_database_root = resolved_database_root.expanduser().resolve()
    if not resolved_database_root.is_dir():
        raise FileNotFoundError(f"BIRD database root does not exist: {resolved_database_root}")

    data_bytes = resolved_data_path.read_bytes()
    data_sha256 = hashlib.sha256(data_bytes).hexdigest()
    try:
        data_text = data_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BirdDatasetError(
            f"BIRD dataset JSON is not valid UTF-8 in {resolved_data_path}: {error}"
        ) from error
    try:
        raw_records = json.loads(data_text)
    except json.JSONDecodeError as error:
        raise BirdDatasetError(f"invalid BIRD JSON in {resolved_data_path}: {error}") from error
    if not isinstance(raw_records, list):
        raise BirdDatasetError("BIRD dataset JSON must contain a top-level list")

    resolved_gold_sql_path: Path | None = None
    external_gold: tuple[tuple[str, str], ...] | None = None
    gold_sql_sha256: str | None = None
    if gold_sql_path is not None:
        resolved_gold_sql_path = Path(gold_sql_path).expanduser().resolve()
        if not resolved_gold_sql_path.is_file():
            raise FileNotFoundError(f"BIRD gold SQL file does not exist: {resolved_gold_sql_path}")
        external_gold, gold_sql_sha256 = _load_bird_gold_sql(resolved_gold_sql_path)
        if len(external_gold) != len(raw_records):
            raise BirdDatasetError(
                "BIRD gold SQL file and dataset JSON have different lengths: "
                f"{len(external_gold)} != {len(raw_records)}"
            )

    selected_records = raw_records if limit is None else raw_records[:limit]
    examples: list[BirdExample] = []
    targets: list[BirdEvaluationTarget] = []
    for source_index, raw_record in enumerate(selected_records):
        if not isinstance(raw_record, dict):
            raise BirdDatasetError(f"record {source_index} must be a JSON object")

        db_id = _required_text(raw_record, "db_id", source_index)
        if Path(db_id).name != db_id or db_id in {".", ".."}:
            raise BirdDatasetError(f"record {source_index} has an unsafe db_id: {db_id!r}")

        question = _required_text(raw_record, "question", source_index)
        if external_gold is None:
            gold_sql = _required_text(raw_record, "SQL", source_index)
        else:
            gold_sql, gold_db_id = external_gold[source_index]
            if gold_db_id != db_id:
                raise BirdDatasetError(
                    f"BIRD gold SQL database mismatch at record {source_index}: "
                    f"{gold_db_id!r} != {db_id!r}"
                )
        evidence_value = raw_record.get("evidence", "")
        if evidence_value is None:
            evidence = ""
        elif isinstance(evidence_value, str):
            evidence = evidence_value
        else:
            raise BirdDatasetError(f"record {source_index} field 'evidence' must be a string or null")

        question_id: Any = raw_record.get("question_id", source_index)
        if isinstance(question_id, bool) or not isinstance(question_id, (int, str)):
            raise BirdDatasetError(f"record {source_index} has an invalid question_id")

        difficulty_value = raw_record.get("difficulty")
        if difficulty_value is None:
            difficulty = "unknown"
        elif isinstance(difficulty_value, str) and difficulty_value.strip():
            difficulty = difficulty_value.strip().lower()
        else:
            raise BirdDatasetError(f"record {source_index} has an invalid difficulty")

        db_path = (resolved_database_root / db_id / f"{db_id}.sqlite").resolve()
        if not db_path.is_file():
            raise FileNotFoundError(
                f"database for BIRD record {source_index} does not exist: {db_path}"
            )
        db_path_string = str(db_path)

        examples.append(
            BirdExample(
                question_id=question_id,
                source_index=source_index,
                db_id=db_id,
                question=question,
                evidence=evidence,
                db_path=db_path_string,
            )
        )
        targets.append(
            BirdEvaluationTarget(
                question_id=question_id,
                source_index=source_index,
                db_id=db_id,
                db_path=db_path_string,
                gold_sql=gold_sql,
                difficulty=difficulty,
            )
        )

    return BirdDataset(
        split=split,
        data_path=str(resolved_data_path),
        database_root=str(resolved_database_root),
        data_sha256=data_sha256,
        examples=tuple(examples),
        targets=tuple(targets),
        gold_sql_path=str(resolved_gold_sql_path) if resolved_gold_sql_path else None,
        gold_sql_sha256=gold_sql_sha256,
    )


def _load_bird_gold_sql(path: Path) -> tuple[tuple[tuple[str, str], ...], str]:
    contents = path.read_bytes()
    sha256 = hashlib.sha256(contents).hexdigest()
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BirdDatasetError(f"BIRD gold SQL is not valid UTF-8 in {path}: {error}") from error

    records: list[tuple[str, str]] = []
    for source_index, line in enumerate(text.splitlines()):
        if not line.strip():
            raise BirdDatasetError(f"BIRD gold SQL line {source_index + 1} is empty")
        try:
            sql, db_id = line.rsplit("\t", 1)
        except ValueError as error:
            raise BirdDatasetError(
                f"BIRD gold SQL line {source_index + 1} must end with a tab-separated db_id"
            ) from error
        sql = sql.strip()
        db_id = db_id.strip()
        if not sql or not db_id:
            raise BirdDatasetError(
                f"BIRD gold SQL line {source_index + 1} has an empty SQL or db_id"
            )
        records.append((sql, db_id))
    return tuple(records), sha256


def _required_text(record: Mapping[str, Any], field_name: str, source_index: int) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise BirdDatasetError(
            f"record {source_index} field {field_name!r} must be a non-empty string"
        )
    return value.strip()
