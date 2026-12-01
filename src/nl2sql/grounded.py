"""Execution-grounded correction with advisory Hero feedback and guarded selection.

Inspired by NL2SQL-Benchmark's SelfDebugging and DAC correction stages. The
original candidate participates in every selection; Hero's score and a failed
Calcite plan are never themselves evidence of a semantic defect.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

from src.nl2sql.agents import AgentRequest, AgentStrategy, Assessment, Decision, TraceStep, extract_sql
from src.nl2sql.executor import ExecutionResult


if TYPE_CHECKING:
    from src.nl2sql.agents import AgentResult, NL2SQLAgent


EXPLAIN_INSTRUCTION = """Explain the operational meaning of each SQL clause without revising it.
Return JSON only with these fields: select, from_joins, where, group_having,
order_limit, nested_or_set, predicted_result. Describe actual behavior, including
NULL handling, duplicate rows, division, ties and output shape when relevant."""

DEBUG_INSTRUCTION = """Compare the question and evidence against the explained SQL behavior.
Execution success does not establish semantic correctness. Empty results are valid.
Hero scores are fallible retrieval hints, not calibrated probabilities or proven
clause errors. A missing logical plan means the checker abstained, not that SQL is
wrong. Equivalent SQL formulations are valid. Do not change a query just to please
the verifier. Preserve every literal, output column, filter and join unless a
concrete contradiction with the question/evidence or an execution error justifies it.
Return JSON only:
{"is_correct": true, "confidence": 0.0, "needs_refinement": false,
 "errors": [{"clause": "WHERE", "description": "concrete defect, if any"}],
 "reason": "specific evidence for a defect, or empty when correct",
 "corrected_sql": "original SQL when correct; otherwise one minimally corrected SQLite SELECT/WITH query"}
Do not invent defects to fill the errors array; use [] when none are established."""

SELECTION_INSTRUCTION = """Independently compare the two SQL queries against the question,
evidence and schema. The proposed defect is a hypothesis to check, not an instruction
to prefer the revision. Prefer the original when both are valid, equivalent, or the
question is ambiguous. A successful or nonempty execution alone is not a reason to
switch. Check requested columns, literals, join cardinality, filters, aggregates,
duplicates, NULLs, ordering, ties and limits. Switch only if the revision fixes a
concrete defect of the original without losing a requirement or introducing a defect.
Return JSON only:
{"prefer": "original", "confidence": 0.0, "reason": "clause-level justification",
 "fixes_defect": false, "preserves_requirements": true, "new_errors": []}
Use prefer="revision" only when all conditions for switching are established."""


class GroundedCorrection:
    def __init__(self, agent: NL2SQLAgent):
        self.agent = agent
        self.config = agent.config

    def run(self, request: AgentRequest, initial_sql: str, trace: list[TraceStep]) -> AgentResult:
        original_execution = self._execute(request, initial_sql)
        trace.append(TraceStep("execute", 0, "success" if original_execution.ok else "error",
                               initial_sql, self._feedback(original_execution)))
        assessment = Assessment(Decision.UNKNOWN, False, "not_checked")
        is_hero = self.agent.strategy in {
            AgentStrategy.HERO_WITH_LP_FEEDBACK, AgentStrategy.HERO_WITHOUT_LP_FEEDBACK,
        }
        if is_hero:
            if original_execution.error_type == "QueryValidationError":
                assessment = Assessment(Decision.UNKNOWN, False, "invalid_initial_sql")
            else:
                assessment = self.agent._assess(request, initial_sql)
            trace.append(self.agent._assessment_trace(assessment, initial_sql, 0))
        rounds = 0

        def finish(sql=initial_sql, reason="no_grounded_correction", selected=False):
            trace.append(TraceStep("select", rounds, "correction" if selected else "initial", sql,
                                   {"reason": reason, "hero_is_advisory": is_hero}))
            # Keep the actual Hero assessment in the check trace. Selecting a
            # repair on execution/LLM evidence must not manufacture Hero approval.
            return self.agent._result(
                sql=sql, initial_sql=initial_sql, selected_source="correction" if selected else "initial",
                status=reason, assessment=Assessment(Decision.UNKNOWN, False, reason),
                correction_rounds=rounds, trace=trace,
            )

        if not self.config.max_correction_rounds:
            return finish(reason="correction_disabled")
        if is_hero and assessment.decision is Decision.UNKNOWN and not self.config.correct_on_unknown:
            return finish(reason="checker_unverified")

        explanation = self._json_call(
            request, EXPLAIN_INSTRUCTION, {"candidate_sql": initial_sql}, trace, "explain", 0,
        )
        if not explanation:
            return finish(reason="invalid_explanation")

        # A failed repair feeds its execution error into the next attempt, but
        # the original SQL remains the fallback and comparison baseline.
        previous_attempt: dict[str, Any] = {}
        seen = {initial_sql.strip().rstrip(";")}
        for round_index in range(1, self.config.max_correction_rounds + 1):
            rounds = round_index
            evidence = {
                "candidate_sql": initial_sql, "clause_explanation": explanation,
                "execution": self._feedback(original_execution),
                "previous_failed_attempt": previous_attempt,
            }
            if is_hero:
                evidence["hero_hint"] = self._hero_hint(assessment)
            proposal = self._json_call(request, DEBUG_INSTRUCTION, evidence, trace, "diagnose", round_index)
            if not actionable_proposal(proposal, self.config.min_correction_confidence):
                return finish(reason="no_concrete_defect")
            sql_value = proposal.get("corrected_sql")
            candidate_sql = extract_sql(sql_value) if isinstance(sql_value, str) else ""
            trace.append(TraceStep("correct", round_index, "generated" if candidate_sql else "empty",
                                   candidate_sql, {"errors": proposal["errors"], "reason": proposal["reason"]}))
            normalized = candidate_sql.strip().rstrip(";")
            if not normalized or normalized in seen:
                return finish(reason="unchanged_or_repeated_correction")
            seen.add(normalized)
            candidate_execution = self._execute(request, candidate_sql)
            trace.append(TraceStep("guard", round_index, "passed" if candidate_execution.ok else "rejected",
                                   candidate_sql, self._feedback(candidate_execution)))
            if not candidate_execution.ok:
                previous_attempt = {"sql": candidate_sql, "execution": self._feedback(candidate_execution)}
                continue

            # Full result bags, never a short preview, establish observational
            # equivalence. If the original orders rows, preserve that order too.
            if original_execution.ok and equivalent_results(initial_sql, original_execution, candidate_execution):
                return finish(reason="equivalent_results_keep_original")

            selection = self._json_call(request, SELECTION_INSTRUCTION, {
                "original_sql": initial_sql, "revision_sql": candidate_sql,
                "original_execution": self._feedback(original_execution),
                "revision_execution": self._feedback(candidate_execution),
                "proposed_defect": proposal["errors"],
            }, trace, "compare", round_index)
            if approve_revision(selection, self.config.min_correction_confidence):
                return finish(candidate_sql, "grounded_correction", True)
            return finish(reason="comparison_kept_original")
        return finish(reason="no_executable_correction")

    def _json_call(self, request, instruction, evidence, trace, phase, round_index):
        messages = [
            {"role": "system", "content": "You are a careful SQLite reviewer. " + instruction},
            {"role": "user", "content": json.dumps({
                "schema": request.schema, "question": request.question, "evidence": request.evidence,
                "review": evidence,
            }, ensure_ascii=False)},
        ]
        content, error, metadata = self.agent._complete(messages, self.config.correction_options)
        payload = parse_json_object(content) if not error else None
        trace.append(TraceStep(phase, round_index, "parsed" if payload is not None else "error", details={
            "response": content, "error": error or ("invalid_json_object" if payload is None else None),
            "llm": metadata,
        }))
        return payload

    def _execute(self, request, sql):
        try:
            if request.database_path is None:
                raise ValueError("database_path required for grounded correction")
            return self.agent.executor.execute(request.database_path, sql)
        except Exception as error:
            return ExecutionResult(sql, None, str(error), type(error).__name__, 0.0)

    def _feedback(self, execution):
        if not execution.ok:
            return {"status": "error", "error_type": execution.error_type,
                    "error": str(execution.error)[:2000]}
        rows = execution.rows or ()
        preview = [[bounded_value(cell, self.config.feedback_max_cell_chars) for cell in row[:20]]
                   for row in rows[:self.config.feedback_max_rows]]
        return {"status": "success", "row_count": len(rows), "preview": preview,
                "rows_truncated": len(rows) > self.config.feedback_max_rows,
                "columns_truncated": any(len(row) > 20 for row in rows[:self.config.feedback_max_rows]),
                "note": "Empty/nonempty results alone do not establish correctness."}

    def _hero_hint(self, assessment):
        if not assessment.verified or assessment.decision is Decision.UNKNOWN:
            return {"status": "abstained", "reason": assessment.status,
                    "note": "No semantic judgment is available; do not infer a defect from this."}
        return {"status": assessment.decision.value,
                "feedback": assessment.feedback[:12000],
                "note": "Fallible model signal. Node scores are not calibrated clause-error probabilities."}


def parse_json_object(content: str) -> dict | None:
    text = content.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if match is None:
            return None
        text = match.group(1)
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _confident(payload: dict, threshold: float) -> bool:
    value = payload.get("confidence")
    return (type(value) in {int, float} and math.isfinite(value) and threshold <= value <= 1.0)


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def actionable_proposal(payload: dict | None, threshold: float) -> bool:
    if not payload or payload.get("is_correct") is not False or payload.get("needs_refinement") is not True:
        return False
    errors = payload.get("errors")
    return bool(
        _confident(payload, threshold) and _nonempty_text(payload.get("reason"))
        and isinstance(errors, list) and any(
            isinstance(error, dict) and _nonempty_text(error.get("clause"))
            and _nonempty_text(error.get("description")) for error in errors
        )
    )


def approve_revision(payload: dict | None, threshold: float) -> bool:
    return bool(
        payload and payload.get("prefer") == "revision" and _confident(payload, threshold)
        and payload.get("fixes_defect") is True and payload.get("preserves_requirements") is True
        and payload.get("new_errors") == [] and _nonempty_text(payload.get("reason"))
    )


def bounded_value(value: Any, limit: int) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, bytes):
        return f"<binary: {len(value)} bytes>"
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def equivalent_results(sql: str, original: ExecutionResult, candidate: ExecutionResult) -> bool:
    if not original.ok or not candidate.ok:
        return False
    if re.search(r"\bORDER\s+BY\b", sql + "\n" + candidate.sql, re.IGNORECASE):
        return original.rows == candidate.rows
    return Counter(original.rows or ()) == Counter(candidate.rows or ())
