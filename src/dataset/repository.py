from __future__ import annotations

from dataclasses import dataclass
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

from torch_geometric.data import Data

from src.dataset.dataset_utils import load_eval_dataset, load_plan_dataset
from src.dataset.sample_identity import with_record_identity
from src.meta import DBMetaAgent


class DatasetAlignmentError(ValueError):
    """Raised when evaluation metadata and logical-plan graphs do not match."""


class _DBMetaSchemaProvider:
    """Pickle-safe default schema provider for spawned data workers."""

    def __init__(self) -> None:
        self.meta_agent = DBMetaAgent()

    def __call__(self, path: str, tight_format: bool) -> str:
        return self.meta_agent.get_schema(path, tight_format=tight_format)


@dataclass(frozen=True)
class TripleStreamExample:
    sample_id: str
    source_example_id: str
    split_group_id: str
    schema_text: str
    question_text: str
    sql_text: str
    graph: Data
    label: int


def _canonical_sql(sql: Any) -> str:
    return str(sql).strip().rstrip(";").strip()


def _graph_sample_id(graph: Data) -> str | None:
    value = getattr(graph, "sample_id", None)
    return str(value) if value else None


def _validate_sql_pair(record: dict[str, Any], graph: Data, index: int) -> None:
    record_sql = _canonical_sql(record["pred"])
    graph_sql = getattr(graph, "original_sql", None)
    if graph_sql is None:
        graph_sql = getattr(graph, "sql", None)
    if graph_sql is None:
        raise DatasetAlignmentError(
            f"Graph at index {index} has neither sample_id nor SQL identity metadata"
        )
    if record_sql != _canonical_sql(graph_sql):
        raise DatasetAlignmentError(
            "Evaluation record and graph SQL differ at index "
            f"{index}: record={record_sql!r}, graph={_canonical_sql(graph_sql)!r}"
        )


def align_records_and_graphs(
    records: Sequence[dict[str, Any]],
    graphs: Sequence[Data],
) -> list[tuple[dict[str, Any], Data]]:
    """Join records and graphs by stable ID, with validated legacy fallback."""
    if len(records) != len(graphs):
        raise DatasetAlignmentError(
            f"Record/graph length mismatch: {len(records)} records, {len(graphs)} graphs"
        )

    record_has_ids = [bool(record.get("sample_id")) for record in records]
    if any(record_has_ids) and not all(record_has_ids):
        raise DatasetAlignmentError(
            "Evaluation artifact mixes ID-aware and legacy records; regenerate it as one version"
        )

    identified_records = [with_record_identity(record) for record in records]
    if not any(record_has_ids):
        # Old augmented artifacts can contain byte-for-byte duplicate records.
        # Positional fallback is already validated against graph SQL below, so
        # assign deterministic occurrence IDs solely to make those rows
        # distinguishable in memory. Newly generated artifacts persist unique
        # IDs and never depend on this fallback.
        base_counts = Counter(record["sample_id"] for record in identified_records)
        occurrences: defaultdict[str, int] = defaultdict(int)
        for index, record in enumerate(identified_records):
            base_id = record["sample_id"]
            if base_counts[base_id] > 1:
                ordinal = occurrences[base_id]
                occurrences[base_id] += 1
                identified_records[index] = with_record_identity(
                    records[index],
                    duplicate_ordinal=ordinal,
                    refresh_sample_id=True,
                )

    record_ids = [record["sample_id"] for record in identified_records]
    if len(set(record_ids)) != len(record_ids):
        raise DatasetAlignmentError("Duplicate sample_id found in evaluation records")

    graph_ids = [_graph_sample_id(graph) for graph in graphs]
    if all(graph_id is not None for graph_id in graph_ids):
        if len(set(graph_ids)) != len(graph_ids):
            raise DatasetAlignmentError("Duplicate sample_id found in logical-plan graphs")
        graph_by_id = dict(zip(graph_ids, graphs))
        record_id_set = set(record_ids)
        missing = [sample_id for sample_id in record_ids if sample_id not in graph_by_id]
        extras = [sample_id for sample_id in graph_ids if sample_id not in record_id_set]
        if missing or extras:
            raise DatasetAlignmentError(
                f"Record/graph ID mismatch: {len(missing)} missing, {len(extras)} extra"
            )
        aligned = [
            (record, graph_by_id[record["sample_id"]])
            for record in identified_records
        ]
        for index, (record, graph) in enumerate(aligned):
            _validate_sql_pair(record, graph, index)
        return aligned

    if any(graph_id is not None for graph_id in graph_ids):
        raise DatasetAlignmentError(
            "Logical-plan artifact mixes ID-aware and legacy graphs; regenerate it as one version"
        )

    aligned = []
    for index, (record, graph) in enumerate(zip(identified_records, graphs)):
        _validate_sql_pair(record, graph, index)
        # Attach the derived ID in memory so downstream code has one contract.
        graph.sample_id = record["sample_id"]
        aligned.append((record, graph))
    return aligned


class TripleStreamRepository:
    """Loads, validates, and materializes verifier examples.

    Storage/alignment and schema access live here; graph tokenization and batch
    construction are intentionally handled by separate components.
    """

    def __init__(
        self,
        dataset_name: str,
        mode: str,
        *,
        tight_format: bool = True,
        schema_provider: Callable[[str, bool], str] | None = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.mode = mode
        self.tight_format = tight_format
        if schema_provider is None:
            schema_provider = _DBMetaSchemaProvider()
        self.schema_provider = schema_provider

    def load(self) -> list[TripleStreamExample]:
        if self.mode == "debug":
            return []

        records = load_eval_dataset(self.dataset_name, self.mode)
        graphs = load_plan_dataset(self.dataset_name, self.mode)
        aligned = align_records_and_graphs(records, graphs)

        schema_by_path: dict[str, str] = {}
        examples = []
        for record, graph in aligned:
            db_path = record["db_path"]
            if db_path not in schema_by_path:
                schema_by_path[db_path] = self.schema_provider(db_path, self.tight_format)

            question = record["question"]
            evidence = record.get("evidence")
            question_text = f"{question} {evidence}" if evidence else question
            examples.append(
                TripleStreamExample(
                    sample_id=record["sample_id"],
                    source_example_id=record["source_example_id"],
                    split_group_id=record["split_group_id"],
                    schema_text=schema_by_path[db_path],
                    question_text=question_text,
                    sql_text=graph.sql,
                    graph=graph,
                    label=1 if record["status"] == "Success" else 0,
                )
            )
        return examples
