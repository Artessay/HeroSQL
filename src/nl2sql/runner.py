"""Resumable, answer-isolated BIRD NL2SQL evaluation runner."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlsplit, urlunsplit

from src.nl2sql.agents import (
    CORRECTION_INSTRUCTION,
    GENERATION_SYSTEM_PROMPT,
    VERIFICATION_INSTRUCTION,
    AgentRequest,
    AgentResult,
    NL2SQLAgent,
    TraceStep,
)
from src.nl2sql.dataset import BirdDataset, BirdEvaluationTarget, BirdExample
from src.nl2sql.replay import InitialPredictionCache
from src.nl2sql.report import EvaluationSummary, ReportPaths, aggregate_scores, write_report
from src.nl2sql.schema import SQLiteSchemaProvider
from src.nl2sql.scoring import BirdExecutionScorer, ScoredPrediction, comparator_metadata


MANIFEST_VERSION = 1
PREDICTION_RECORD_VERSION = 1
PREDICTIONS_FILENAME = "predictions.jsonl"
MANIFEST_FILENAME = "manifest.json"

GENERATION_USER_TEMPLATE = (
    "The database schema is as follows:\n{schema}\n"
    "Write Sql for the following question: {question}"
    "{evidence_section}\n"
    "And lastly, only write sql with no comments."
)

COMPARATOR_METADATA = comparator_metadata("row_count_then_set")
HERO_RESUME_POLICY = {
    "identity_required_for_existing_records": True,
    "known_mismatch_overridable": False,
}

_VERIFIER_FAILURE_STATUSES = frozenset(
    {
        "ambiguous_prompt_verdict",
        "hero_error",
        "hero_missing_verdict",
        "invalid_response",
        "prompt_verifier_error",
        "skipped_logical_plan_generation",
        "timeout",
        "transport_error",
    }
)


class RunnerStateError(RuntimeError):
    """Raised when an output directory cannot safely be started or resumed."""


@dataclass(frozen=True, slots=True)
class RunDiagnostics:
    total_examples: int
    generated_examples: int
    generation_failures: int
    runner_failures: int
    verifier_examples_checked: int
    verifier_checks: int
    verifier_verified_checks: int
    verifier_unverified_checks: int
    verifier_unknown_checks: int
    verifier_failures: int
    resumed_examples: int

    @property
    def verifier_decision_coverage(self) -> float:
        if not self.verifier_checks:
            return 0.0
        decided = self.verifier_checks - self.verifier_unknown_checks
        return decided / self.verifier_checks

    def to_dict(self) -> dict[str, int | float]:
        return {
            **asdict(self),
            "verifier_decision_coverage": self.verifier_decision_coverage,
        }


@dataclass(frozen=True, slots=True)
class RunnerArtifacts:
    output_dir: Path
    manifest_path: Path
    predictions_path: Path
    report_paths: ReportPaths
    summary: EvaluationSummary
    diagnostics: RunDiagnostics


@dataclass(frozen=True, slots=True)
class _PredictionFileRepair:
    """A deferred repair discovered while parsing predictions read-only."""

    truncate_at: int | None = None
    append_newline: bool = False


def build_generation_messages(example: BirdExample, schema: str) -> tuple[dict[str, str], ...]:
    """Build the complete LLM input from an allow-listed, answer-free object."""

    evidence_section = (
        "\n Consider the extra knowledge, it is very useful to help you understand the "
        f"question and the corresponding sql: {example.evidence}"
        if example.evidence
        else ""
    )
    user_prompt = GENERATION_USER_TEMPLATE.format(
        schema=schema,
        question=example.question,
        evidence_section=evidence_section,
    )
    return (
        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    )


class NL2SQLRunner:
    """Run one strategy, persist every item, and derive execution accuracy.

    The runner receives LLM-safe examples and scorer-only targets as separate
    objects.  A record is appended even when schema rendering, generation, or
    scoring fails, so the evaluation denominator always remains the dataset
    size.  On resume, only records already committed to ``predictions.jsonl``
    are skipped.
    """

    def __init__(
        self,
        *,
        dataset: BirdDataset,
        agent: NL2SQLAgent,
        output_dir: str | Path,
        schema_provider: SQLiteSchemaProvider | None = None,
        scorer: BirdExecutionScorer | None = None,
        resume: bool = False,
        manifest_metadata: Mapping[str, Any] | None = None,
        progress: Callable[[str], None] | None = None,
        initial_predictions: str | Path | None = None,
    ) -> None:
        self.dataset = dataset
        self.agent = agent
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.schema_provider = schema_provider or SQLiteSchemaProvider()
        self.scorer = scorer or BirdExecutionScorer()
        self.resume = resume
        self.manifest_metadata = dict(manifest_metadata or {})
        self.progress = progress
        self.initial_predictions = (
            InitialPredictionCache(initial_predictions, dataset) if initial_predictions is not None else None
        )

    def run(self) -> RunnerArtifacts:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with _exclusive_directory_lock(self.output_dir):
            return self._run_locked()

    def _run_locked(self) -> RunnerArtifacts:
        manifest_path = self.output_dir / MANIFEST_FILENAME
        predictions_path = self.output_dir / PREDICTIONS_FILENAME
        candidate_manifest = self._build_manifest()

        if predictions_path.exists():
            records, pending_repair = self._load_records(predictions_path)
        else:
            records, pending_repair = {}, _PredictionFileRepair()
        expected_ids = {example.example_id for example in self.dataset.examples}
        unexpected_ids = set(records) - expected_ids
        if unexpected_ids:
            unexpected = ", ".join(sorted(unexpected_ids)[:3])
            raise RunnerStateError(f"prediction file contains examples outside this run: {unexpected}")
        for example in self.dataset.examples:
            if example.example_id in records:
                _validate_record_identity(records[example.example_id], example)
        manifest = self._prepare_manifest(
            manifest_path,
            predictions_path,
            candidate_manifest,
            has_committed_records=bool(records),
        )
        _require_available_hero_identity_for_existing_records(
            candidate_manifest,
            records,
        )
        self._apply_prediction_file_repair(predictions_path, pending_repair)

        resumed_examples = len(records)
        schema_cache: dict[str, str] = {}
        with predictions_path.open("a", encoding="utf-8") as stream:
            for position, (example, target) in enumerate(
                self.dataset.evaluation_pairs(),
                start=1,
            ):
                if example.example_id in records:
                    continue
                record = self._evaluate_one(example, target, schema_cache)
                self._append_record(stream, record)
                records[example.example_id] = record
                if self.progress is not None:
                    self.progress(
                        f"[{position}/{len(self.dataset)}] {example.example_id}: "
                        f"{record['agent']['status']}, correct={record['score']['correct']}"
                    )

        ordered_records = [records[example.example_id] for example in self.dataset.examples]
        scores = tuple(ScoredPrediction.from_dict(record["score"]) for record in ordered_records)
        summary = aggregate_scores(scores)
        diagnostics = _diagnostics(ordered_records, resumed_examples=resumed_examples)
        report_paths = write_report(
            summary,
            self.output_dir,
            title=self._report_title(),
            metadata={
                "manifest": MANIFEST_FILENAME,
                "run_signature": manifest["run_signature"],
                "completed_at": _utc_now(),
                "strategy": _strategy_name(self.agent),
                "model": _llm_metadata(self.agent).get("model"),
                "gold": manifest["evaluation"]["gold"],
                "comparator": manifest["evaluation"]["comparator"],
                "diagnostics": diagnostics.to_dict(),
            },
        )
        return RunnerArtifacts(
            output_dir=self.output_dir,
            manifest_path=manifest_path,
            predictions_path=predictions_path,
            report_paths=report_paths,
            summary=summary,
            diagnostics=diagnostics,
        )

    def _evaluate_one(
        self,
        example: BirdExample,
        target: BirdEvaluationTarget,
        schema_cache: dict[str, str],
    ) -> dict[str, Any]:
        runner_error: str | None = None
        try:
            if example.db_path not in schema_cache:
                schema_cache[example.db_path] = self.schema_provider.get_schema(example.db_path)
            schema = schema_cache[example.db_path]
            request = AgentRequest(
                db_name=example.db_id,
                question=example.question,
                generation_messages=build_generation_messages(example, schema),
                database_path=example.db_path,
                schema=schema,
                evidence=example.evidence,
            )
            if self.initial_predictions is None:
                agent_result = self.agent.run(request)
            else:
                agent_result = self.agent.run(
                    request, initial=self.initial_predictions.predictions[example.example_id],
                )
        except Exception as error:
            runner_error = f"{type(error).__name__}: {error}"
            agent_result = _failed_agent_result(self.agent, runner_error)

        try:
            score = self.scorer.score(target, agent_result.sql)
        except Exception as error:
            scoring_error = f"{type(error).__name__}: {error}"
            runner_error = f"{runner_error}; {scoring_error}" if runner_error else scoring_error
            score = _failed_score(target, agent_result.sql, error)

        record: dict[str, Any] = {
            "record_version": PREDICTION_RECORD_VERSION,
            "example_id": example.example_id,
            "question_id": example.question_id,
            "source_index": example.source_index,
            "db_id": example.db_id,
            "agent": agent_result.to_dict(),
            "score": score.to_dict(),
            "recorded_at": _utc_now(),
        }
        if runner_error:
            record["runner_error"] = runner_error
        if self.initial_predictions is not None:
            # Paired accuracy belongs exclusively to the evaluator, after the
            # agent has made its final selection.
            if agent_result.initial_sql == agent_result.sql:
                initial_score = score
            else:
                initial_score = self.scorer.score(target, agent_result.initial_sql)
            record["initial_score"] = initial_score.to_dict()
        return record

    def _build_manifest(self) -> dict[str, Any]:
        _require_unchanged_dataset_source(
            Path(self.dataset.data_path),
            self.dataset.data_sha256,
            description="BIRD dataset JSON",
        )
        if self.dataset.gold_sql_path is not None:
            _require_unchanged_dataset_source(
                Path(self.dataset.gold_sql_path),
                self.dataset.gold_sql_sha256,
                description="BIRD gold SQL file",
            )
        data_sha256 = self.dataset.data_sha256
        gold_metadata = _gold_source_metadata(self.dataset, data_sha256=data_sha256)
        scoring_metadata = _scorer_comparator_metadata(self.scorer)
        base_manifest: dict[str, Any] = {
            "manifest_version": MANIFEST_VERSION,
            "created_at": _utc_now(),
            "dataset": {
                "name": "bird",
                "split": self.dataset.split,
                "data_path": self.dataset.data_path,
                "database_root": self.dataset.database_root,
                "data_sha256": data_sha256,
                "gold": gold_metadata,
                **_database_snapshot_metadata(self.dataset),
                "total_examples": len(self.dataset),
                "example_ids": [example.example_id for example in self.dataset.examples],
            },
            "agent": _agent_metadata(self.agent),
            "llm": _llm_metadata(self.agent),
            "hero": _hero_metadata(self.agent),
            "schema": _component_metadata(self.schema_provider),
            "executor": _component_metadata(getattr(self.scorer, "executor", None)),
            "prompts": {
                "generation_system": GENERATION_SYSTEM_PROMPT,
                "generation_user_template": GENERATION_USER_TEMPLATE,
                "verification_instruction": VERIFICATION_INSTRUCTION,
                "correction_instruction": CORRECTION_INSTRUCTION,
            },
            # Keep the top-level alias for existing consumers while the
            # evaluation object records the complete scorer-side contract.
            "comparator": scoring_metadata,
            "evaluation": {
                "gold": gold_metadata,
                "comparator": scoring_metadata,
            },
            "repository": _repository_metadata(),
            "output": {
                "predictions": PREDICTIONS_FILENAME,
                "summary_json": "summary.json",
                "summary_markdown": "summary.md",
            },
        }
        if self.initial_predictions is not None:
            self.initial_predictions.validate_databases(base_manifest["dataset"]["database_file_sha256"])
            base_manifest["initial_predictions"] = self.initial_predictions.metadata
        manifest = _deep_merge(base_manifest, _json_safe(self.manifest_metadata))
        signature_payload = _manifest_signature_payload(manifest)
        repository_value = signature_payload.get("repository")
        repository_signature = dict(repository_value) if isinstance(repository_value, Mapping) else {}
        # Output files inside the worktree may change this flag between the
        # first run and resume; the source digest below is the stable code key.
        repository_signature.pop("git_dirty", None)
        signature_payload["repository"] = repository_signature
        manifest["run_signature"] = hashlib.sha256(
            json.dumps(signature_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return manifest

    def _prepare_manifest(
        self,
        manifest_path: Path,
        predictions_path: Path,
        candidate: dict[str, Any],
        *,
        has_committed_records: bool,
    ) -> dict[str, Any]:
        if manifest_path.exists():
            if not self.resume:
                raise RunnerStateError(
                    f"run output already exists: {manifest_path}; pass --resume or choose another directory"
                )
            existing = _read_json_object(manifest_path)
            if existing.get("run_signature") != candidate.get("run_signature"):
                if has_committed_records:
                    raise RunnerStateError(
                        "cannot resume because the dataset, model, prompts, or run configuration changed"
                    )
                # No usable prediction has been committed, so replacing a
                # stale startup manifest cannot mix outputs from two runs.
                _write_json_atomic(manifest_path, candidate)
                return candidate
            return existing

        if predictions_path.exists():
            raise RunnerStateError(
                f"cannot use {predictions_path} without its matching {MANIFEST_FILENAME}"
            )
        _write_json_atomic(manifest_path, candidate)
        return candidate

    @staticmethod
    def _load_records(
        path: Path,
    ) -> tuple[dict[str, dict[str, Any]], _PredictionFileRepair]:
        """Parse committed records and describe, but do not apply, a tail repair."""

        records: dict[str, dict[str, Any]] = {}
        truncate_at: int | None = None
        append_newline = False
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                line_start = stream.tell() - len(raw_line)
                terminated = raw_line.endswith(b"\n")
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as error:
                    if not terminated:
                        truncate_at = line_start
                        break
                    raise RunnerStateError(
                        f"invalid UTF-8 in {path} at line {line_number}: {error}"
                    ) from error
                if not line.strip():
                    if not terminated:
                        truncate_at = line_start
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    # A crash can leave only the final append incomplete.  It
                    # was never committed as a usable JSONL record, so resume
                    # reclaims that tail and evaluates the example again.
                    if not terminated:
                        truncate_at = line_start
                        break
                    raise RunnerStateError(
                        f"invalid JSON in {path} at line {line_number}: {error}"
                    ) from error
                if not isinstance(value, dict):
                    raise RunnerStateError(f"prediction line {line_number} must be a JSON object")
                example_id = value.get("example_id")
                if not isinstance(example_id, str) or not example_id:
                    raise RunnerStateError(f"prediction line {line_number} has no example_id")
                if value.get("record_version") != PREDICTION_RECORD_VERSION:
                    raise RunnerStateError(
                        f"prediction line {line_number} uses an unsupported record version"
                    )
                if example_id in records:
                    raise RunnerStateError(f"duplicate prediction record for {example_id}")
                score = value.get("score")
                if not isinstance(score, dict):
                    raise RunnerStateError(f"prediction line {line_number} has no score object")
                agent = value.get("agent")
                if not isinstance(agent, dict) or not isinstance(agent.get("status"), str):
                    raise RunnerStateError(f"prediction line {line_number} has no valid agent result")
                try:
                    restored_score = ScoredPrediction.from_dict(score)
                except (KeyError, TypeError, ValueError) as error:
                    raise RunnerStateError(
                        f"invalid score in {path} at line {line_number}: {error}"
                    ) from error
                if restored_score.example_id != example_id:
                    raise RunnerStateError(
                        f"prediction line {line_number} score belongs to {restored_score.example_id}, "
                        f"not {example_id}"
                    )
                records[example_id] = value
                append_newline = not terminated

        return records, _PredictionFileRepair(
            truncate_at=truncate_at,
            append_newline=append_newline and truncate_at is None,
        )

    @staticmethod
    def _apply_prediction_file_repair(
        path: Path,
        repair: _PredictionFileRepair,
    ) -> None:
        """Apply a parsed tail repair only after all resume gates approve."""

        if repair.truncate_at is not None:
            with path.open("r+b") as stream:
                stream.truncate(repair.truncate_at)
                stream.flush()
                os.fsync(stream.fileno())
        elif repair.append_newline:
            # A valid final JSON object without its separator is complete and
            # may be skipped, but add the separator before future appends.
            with path.open("ab") as stream:
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())

    @staticmethod
    def _append_record(stream: TextIO, record: Mapping[str, Any]) -> None:
        stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    def _report_title(self) -> str:
        strategy = _strategy_name(self.agent)
        model = _llm_metadata(self.agent).get("model")
        suffix = f" ({strategy}, {model})" if model else f" ({strategy})"
        return "NL2SQL execution accuracy" + suffix


def _failed_agent_result(agent: Any, error: str) -> AgentResult:
    return AgentResult(
        strategy=_strategy_name(agent),
        sql="",
        initial_sql="",
        selected_source="initial",
        status="runner_failed",
        verified=False,
        is_correct=None,
        correction_rounds=0,
        trace=(TraceStep("runner", 0, "error", details={"error": error}),),
    )


@contextmanager
def _exclusive_directory_lock(directory: Path):
    """Prevent two runner processes from appending to one JSONL concurrently."""

    descriptor = os.open(directory, os.O_RDONLY)
    locked = False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as error:
            raise RunnerStateError(
                f"another NL2SQL runner is already using output directory: {directory}"
            ) from error
        yield
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _failed_score(
    target: BirdEvaluationTarget,
    predicted_sql: str,
    error: Exception,
) -> ScoredPrediction:
    return ScoredPrediction(
        example_id=target.example_id,
        question_id=target.question_id,
        source_index=target.source_index,
        db_id=target.db_id,
        difficulty=target.difficulty,
        predicted_sql=predicted_sql,
        correct=False,
        prediction_execution_error=f"scoring failed: {error}",
        prediction_error_type=type(error).__name__,
        gold_execution_error=None,
        gold_error_type=None,
        predicted_row_count=None,
        gold_row_count=None,
    )


def _diagnostics(
    records: Sequence[Mapping[str, Any]],
    *,
    resumed_examples: int,
) -> RunDiagnostics:
    checks: list[Mapping[str, Any]] = []
    examples_checked = 0
    generation_failures = 0
    runner_failures = 0
    for record in records:
        agent = record.get("agent")
        if not isinstance(agent, Mapping):
            continue
        status = agent.get("status")
        runner_failures += status == "runner_failed"
        trace = agent.get("trace")
        generation_failed = status == "generation_failed"
        if isinstance(trace, Sequence) and not isinstance(trace, (str, bytes, bytearray)):
            generation_failed = generation_failed or any(
                isinstance(step, Mapping)
                and step.get("phase") == "generate"
                and step.get("outcome") in {"empty", "error"}
                for step in trace
            )
        generation_failures += generation_failed
        item_checks = []
        if isinstance(trace, Sequence) and not isinstance(trace, (str, bytes, bytearray)):
            item_checks = [
                step
                for step in trace
                if (
                    isinstance(step, Mapping)
                    and step.get("phase") == "check"
                    and _checker_was_invoked(step)
                )
            ]
        if item_checks:
            examples_checked += 1
            checks.extend(item_checks)

    verified_checks = 0
    unverified_checks = 0
    unknown_checks = 0
    failures = 0
    for check in checks:
        details = check.get("details")
        details = details if isinstance(details, Mapping) else {}
        verified_checks += details.get("verified") is True
        unverified_checks += details.get("verified") is not True
        unknown_checks += check.get("outcome") == "unknown"
        status = str(details.get("status") or "")
        failures += status in _VERIFIER_FAILURE_STATUSES or status.startswith("http_")

    return RunDiagnostics(
        total_examples=len(records),
        generated_examples=len(records) - generation_failures - runner_failures,
        generation_failures=generation_failures,
        runner_failures=runner_failures,
        verifier_examples_checked=examples_checked,
        verifier_checks=len(checks),
        verifier_verified_checks=verified_checks,
        verifier_unverified_checks=unverified_checks,
        verifier_unknown_checks=unknown_checks,
        verifier_failures=failures,
        resumed_examples=resumed_examples,
    )


def _checker_was_invoked(step: Mapping[str, Any]) -> bool:
    """Distinguish a real checker call from a synthetic assessment trace.

    New records carry an explicit marker.  The status fallback preserves
    correct diagnostics when resuming older JSONL records written before the
    marker existed; ``empty_sql`` was the only synthetic ``check`` status.
    """

    details = step.get("details")
    details = details if isinstance(details, Mapping) else {}
    marker = details.get("checker_invoked")
    if isinstance(marker, bool):
        return marker
    return details.get("status") != "empty_sql"


def _strategy_name(agent: Any) -> str:
    strategy = getattr(agent, "strategy", "unknown")
    return str(strategy.value if isinstance(strategy, Enum) else strategy)


def _validate_record_identity(record: Mapping[str, Any], example: BirdExample) -> None:
    expected = {
        "example_id": example.example_id,
        "question_id": example.question_id,
        "source_index": example.source_index,
        "db_id": example.db_id,
    }
    for field_name, expected_value in expected.items():
        if record.get(field_name) != expected_value:
            raise RunnerStateError(
                f"prediction identity mismatch for {example.example_id}: "
                f"{field_name}={record.get(field_name)!r}, expected {expected_value!r}"
            )


def _agent_metadata(agent: Any) -> dict[str, Any]:
    config = getattr(agent, "config", None)
    return {
        "strategy": _strategy_name(agent),
        "config": _json_safe(asdict(config) if is_dataclass(config) else {}),
    }


def _llm_metadata(agent: Any) -> dict[str, Any]:
    llm = getattr(agent, "llm", None)
    if llm is None:
        return {}
    return _without_none(
        {
            "model": getattr(llm, "model", None),
            "endpoint": _redact_url(getattr(llm, "endpoint", None)),
            "endpoint_sha256": _secret_safe_fingerprint(getattr(llm, "endpoint", None)),
            "timeout_seconds": getattr(llm, "timeout_seconds", None),
            "max_retries": getattr(llm, "max_retries", None),
            "backoff_seconds": getattr(llm, "backoff_seconds", None),
        }
    )


def _hero_metadata(agent: Any) -> dict[str, Any]:
    verifier = getattr(agent, "verifier", None)
    if verifier is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "resume_policy": dict(HERO_RESUME_POLICY),
        "identity": _hero_identity_metadata(verifier),
        **_without_none(
            {
                "url": _redact_url(getattr(verifier, "url", None)),
                "url_sha256": _secret_safe_fingerprint(getattr(verifier, "url", None)),
                "threshold": getattr(verifier, "threshold", None),
                "timeout_seconds": getattr(verifier, "timeout_seconds", None),
                "metadata_timeout_seconds": getattr(
                    verifier,
                    "metadata_timeout_seconds",
                    None,
                ),
                "max_retries": getattr(verifier, "max_retries", None),
                "backoff_seconds": getattr(verifier, "backoff_seconds", None),
            }
        ),
    }


def _require_available_hero_identity_for_existing_records(
    current_manifest: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
) -> None:
    """Reject an unverifiable Hero resume before opening the JSONL for append."""

    if not records:
        return
    hero = current_manifest.get("hero")
    if not isinstance(hero, Mapping) or hero.get("enabled") is not True:
        return
    identity = hero.get("identity")
    status = identity.get("status") if isinstance(identity, Mapping) else "unknown"
    if status == "available":
        return
    raise RunnerStateError(
        "cannot resume a Hero run with committed prediction records while the "
        f"current Hero identity is {status!r}; restore GET /hero/metadata or "
        "choose a new output directory"
    )


def _hero_identity_metadata(verifier: Any) -> dict[str, Any]:
    metadata_url = getattr(verifier, "metadata_url", None)
    result: dict[str, Any] = {
        **_without_none(
            {
                "metadata_endpoint": _redact_url(metadata_url),
                "metadata_endpoint_sha256": _secret_safe_fingerprint(metadata_url),
            }
        )
    }
    fetch_metadata = getattr(verifier, "fetch_metadata", None)
    if not callable(fetch_metadata):
        return {
            **result,
            "status": "unknown",
            "observation": {"reason": "metadata_not_supported_by_client"},
        }

    try:
        probe = fetch_metadata()
    except Exception as error:
        return {
            **result,
            "status": "unavailable",
            "observation": {
                "reason": "metadata_probe_error",
                "error_type": type(error).__name__,
            },
        }

    if is_dataclass(probe) and not isinstance(probe, type):
        probe_value: Any = asdict(probe)
    elif isinstance(probe, Mapping):
        probe_value = dict(probe)
    else:
        return {
            **result,
            "status": "unknown",
            "observation": {"reason": "invalid_metadata_probe_result"},
        }
    if not isinstance(probe_value, Mapping):
        return {
            **result,
            "status": "unknown",
            "observation": {"reason": "invalid_metadata_probe_result"},
        }

    status = probe_value.get("status")
    if status not in {"available", "unavailable", "unknown"}:
        return {
            **result,
            "status": "unknown",
            "observation": {"reason": "invalid_metadata_probe_status"},
        }

    result["status"] = status
    metadata = probe_value.get("metadata")
    if status == "available" and isinstance(metadata, Mapping):
        normalized_metadata = _json_safe(dict(metadata))
        result["metadata"] = normalized_metadata
        result["metadata_sha256"] = hashlib.sha256(
            json.dumps(
                normalized_metadata,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
    elif status == "available":
        result["status"] = "unknown"

    observation = _without_none(
        {
            "reason": probe_value.get("reason"),
            "http_status": probe_value.get("http_status"),
            "error_type": probe_value.get("error_type"),
        }
    )
    if status == "available" and result["status"] == "unknown":
        observation["reason"] = "available_probe_missing_metadata"
    if observation:
        result["observation"] = _json_safe(observation)
    return result


def _component_metadata(component: Any) -> dict[str, Any]:
    if component is None:
        return {}
    values = {
        "class": f"{type(component).__module__}.{type(component).__qualname__}",
    }
    for name in (
        "timeout_seconds",
        "progress_steps",
        "sample_rows",
        "max_insert_length",
    ):
        if hasattr(component, name):
            values[name] = getattr(component, name)
    return _json_safe(values)


def _scorer_comparator_metadata(scorer: Any) -> dict[str, Any]:
    metadata = getattr(scorer, "comparator_metadata", None)
    if isinstance(metadata, Mapping):
        return _json_safe(dict(metadata))
    return {
        "name": "unknown",
        "scorer_class": f"{type(scorer).__module__}.{type(scorer).__qualname__}",
    }


def _gold_source_metadata(
    dataset: BirdDataset,
    *,
    data_sha256: str,
) -> dict[str, Any]:
    gold_sql_path = getattr(dataset, "gold_sql_path", None)
    if gold_sql_path:
        path = Path(gold_sql_path)
        return {
            "source": "gold_sql_file",
            "path": str(path),
            "sha256": dataset.gold_sql_sha256,
            "format": "sql_tab_db_id",
        }
    return {
        "source": "dataset_json_field",
        "path": dataset.data_path,
        "sha256": data_sha256,
        "field": "SQL",
    }


def _repository_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    sha = _git_output(root, "rev-parse", "HEAD")
    status = _git_output(root, "status", "--porcelain")
    source_hasher = hashlib.sha256()
    for source_file in sorted((root / "src" / "nl2sql").glob("*.py")):
        source_hasher.update(source_file.name.encode("utf-8"))
        source_hasher.update(source_file.read_bytes())
    return {
        "git_sha": sha,
        "git_dirty": bool(status) if status is not None else None,
        "nl2sql_source_sha256": source_hasher.hexdigest(),
    }


def _database_snapshot_metadata(dataset: BirdDataset) -> dict[str, Any]:
    """Fingerprint every database used by the run without storing its contents."""

    database_files = sorted({(example.db_id, example.db_path) for example in dataset.examples})
    aggregate = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    for db_id, database_path in database_files:
        digest = _file_sha256(Path(database_path))
        file_hashes[db_id] = digest
        aggregate.update(db_id.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(digest.encode("ascii"))
        aggregate.update(b"\0")
    return {
        "database_count": len(database_files),
        "database_sha256": aggregate.hexdigest(),
        "database_file_sha256": file_hashes,
    }


def _git_output(root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _deep_merge(
    base: dict[str, Any],
    extra: Mapping[str, Any],
    *,
    path: str = "manifest",
) -> dict[str, Any]:
    """Add caller metadata without allowing it to rewrite measured facts."""

    result = dict(base)
    for key, value in extra.items():
        field_path = f"{path}.{key}"
        if key not in result:
            result[key] = value
        elif isinstance(result[key], dict) and isinstance(value, Mapping):
            result[key] = _deep_merge(result[key], value, path=field_path)
        elif result[key] != value:
            raise ValueError(f"manifest metadata cannot override measured field {field_path}")
        else:
            result[key] = value
    return result


def _manifest_signature_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Build the stable resume key while excluding probe-only observations."""

    payload = {
        key: value for key, value in manifest.items() if key not in {"created_at", "run_signature"}
    }
    hero = payload.get("hero")
    if isinstance(hero, Mapping):
        hero_signature = dict(hero)
        identity = hero_signature.get("identity")
        if isinstance(identity, Mapping):
            identity_signature = dict(identity)
            identity_signature.pop("observation", None)
            hero_signature["identity"] = identity_signature
        payload["hero"] = hero_signature
    return payload


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _without_none(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _redact_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        netloc = hostname
        if parsed.port is not None:
            netloc += f":{parsed.port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        return "<redacted-url>"


def _secret_safe_fingerprint(value: Any) -> str | None:
    """Retain exact endpoint identity for resume checks without exposing credentials."""

    if not isinstance(value, str) or not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RunnerStateError(f"invalid JSON manifest at {path}: {error}") from error
    if not isinstance(value, dict):
        raise RunnerStateError(f"manifest must be a JSON object: {path}")
    return value


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _require_unchanged_dataset_source(
    path: Path,
    expected_sha256: str | None,
    *,
    description: str,
) -> None:
    """Reject a path whose bytes no longer match the loaded dataset snapshot."""

    if not expected_sha256:
        raise RunnerStateError(
            f"cannot run because the loaded {description} has no SHA-256 snapshot: {path}"
        )
    try:
        current_sha256 = _file_sha256(path)
    except OSError as error:
        raise RunnerStateError(
            f"cannot run because the {description} is unavailable after dataset loading: {path}"
        ) from error
    if current_sha256 != expected_sha256:
        raise RunnerStateError(
            f"cannot run because the {description} changed after dataset loading: {path}"
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "COMPARATOR_METADATA",
    "GENERATION_USER_TEMPLATE",
    "NL2SQLRunner",
    "RunDiagnostics",
    "RunnerArtifacts",
    "RunnerStateError",
    "build_generation_messages",
]
