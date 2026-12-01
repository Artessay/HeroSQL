import hashlib
import json
import unicodedata
from typing import Any, Mapping


IDENTITY_VERSION = 2
SPLIT_GROUP_PREFIX = f"question-v{IDENTITY_VERSION}-"


def _stable_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_identity_text(value: Any) -> str:
    """Normalize human-authored identity fields without changing their meaning."""

    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(normalized.casefold().split())


def _database_identity(record: Mapping[str, Any]) -> str:
    """Prefer the stable database name and fall back to its normalized path."""

    db_id = _normalize_identity_text(record.get("db_id"))
    if db_id:
        return f"db_id:{db_id}"
    return f"db_path:{_normalize_identity_text(record.get('db_path'))}"


def build_split_group_id(record: Mapping[str, Any]) -> str:
    """Return the stable group used to keep one question in one split.

    Candidate SQL, gold SQL, and status are deliberately excluded: all rows for
    the same normalized database/question pair must remain together even when
    an upstream source rewrites the gold SQL or varies casing/whitespace.
    """
    existing = record.get("split_group_id")
    if existing and str(existing).startswith(SPLIT_GROUP_PREFIX):
        return str(existing)

    payload = {
        "version": IDENTITY_VERSION,
        "database": _database_identity(record),
        "question": _normalize_identity_text(record.get("question")),
    }
    return f"{SPLIT_GROUP_PREFIX}{_stable_digest(payload)}"


def build_source_example_id(
    record: Mapping[str, Any],
    *,
    dataset_name: str | None = None,
    mode: str | None = None,
    source_index: int | None = None,
) -> str:
    existing = record.get("source_example_id")
    if existing:
        return str(existing)

    # During raw preprocessing, retain the source position (or native ID) so
    # duplicate source rows remain distinguishable. Legacy processed artifacts
    # do not have that information and safely fall back to the question group.
    if source_index is None and dataset_name is None and mode is None:
        return build_split_group_id(record).replace("question-", "source-", 1)

    payload = {
        "version": IDENTITY_VERSION,
        "dataset": dataset_name or "",
        "mode": mode or "",
        "native_id": record.get("question_id", source_index),
        "source_index": source_index,
        "split_group_id": build_split_group_id(record),
    }
    return f"source-{_stable_digest(payload)}"


def build_sample_id(
    record: Mapping[str, Any],
    *,
    duplicate_ordinal: int | None = None,
    use_existing: bool = True,
) -> str:
    existing = record.get("sample_id") if use_existing else None
    if existing:
        return str(existing)

    predicted_sql = record.get("pred")
    if predicted_sql is None:
        raise ValueError("Cannot build sample_id before candidate SQL field `pred` exists")

    payload = {
        "version": IDENTITY_VERSION,
        "source_example_id": build_source_example_id(record),
        "pred": str(predicted_sql).strip(),
        # `question_id` is historically a candidate-row ID in processed
        # artifacts. New artifacts additionally retain the candidate position
        # within the source answer list. These discriminators keep identical
        # candidate SQL rows distinct without putting status into the identity.
        "candidate_index": record.get("candidate_index"),
        "legacy_candidate_id": record.get("question_id"),
        "augmentation_index": record.get("augmentation_index"),
        # Exact duplicate rows exist in old augmented artifacts. They have no
        # durable discriminator, so the validated legacy loader supplies the
        # occurrence number while it is still using positional fallback.
        "duplicate_ordinal": duplicate_ordinal,
    }
    return f"sample-{_stable_digest(payload)}"


def with_record_identity(
    record: Mapping[str, Any],
    *,
    dataset_name: str | None = None,
    mode: str | None = None,
    source_index: int | None = None,
    include_sample_id: bool | None = None,
    duplicate_ordinal: int | None = None,
    refresh_sample_id: bool = False,
) -> dict[str, Any]:
    """Copy a record and attach stable source, split, and sample identities."""
    identified = dict(record)
    identified["split_group_id"] = build_split_group_id(identified)
    identified["source_example_id"] = build_source_example_id(
        identified,
        dataset_name=dataset_name,
        mode=mode,
        source_index=source_index,
    )

    should_add_sample = "pred" in identified if include_sample_id is None else include_sample_id
    if should_add_sample:
        identified["sample_id"] = build_sample_id(
            identified,
            duplicate_ordinal=duplicate_ordinal,
            use_existing=not refresh_sample_id,
        )
    return identified
