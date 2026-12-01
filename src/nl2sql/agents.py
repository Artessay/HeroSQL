"""Small, dependency-free agents for NL2SQL generation and correction.

The module deliberately contains only orchestration.  Model calls, Hero calls,
and SQL execution are injected, which keeps the policy easy to test and keeps
gold SQL out of the generation path.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from src.nl2sql.replay import InitialPrediction


Message = Mapping[str, str]


GENERATION_SYSTEM_PROMPT = (
    "As a data analysis expert, you are to extract the necessary information from the data "
    "provided and output the corresponding SQL query based on the user's question."
)
VERIFICATION_INSTRUCTION = (
    "Check whether the SQL answers the question using the supplied database schema. "
    "Reply with exactly APPROVE or REJECT and no other text."
)
CORRECTION_INSTRUCTION = (
    "The candidate SQL was not confidently approved. Correct it so that it answers the "
    "original question. Return only one read-only SQL query and no explanation."
)


class LLMClient(Protocol):
    """The part of :class:`RemoteLLMClient` used by the agent."""

    def complete(self, messages: Sequence[Message], **options: Any) -> Any: ...


class VerifierClient(Protocol):
    """The part of :class:`HeroVerifierClient` used by the agent."""

    def verify(self, db_name: str, question: str, sql: str) -> Any: ...


class SQLExecutor(Protocol):
    """Execution interface used only to reject broken correction candidates."""

    def execute(self, database_path: str | Path, sql: str) -> Any: ...


class AgentStrategy(str, Enum):
    NO_CORRECTION = "no_correction"
    PROMPT_VERIFIER = "prompt_verifier"
    HERO_WITHOUT_LP_FEEDBACK = "hero_without_lp_feedback"
    HERO_WITH_LP_FEEDBACK = "hero_with_lp_feedback"


SUPPORTED_STRATEGIES = tuple(strategy.value for strategy in AgentStrategy)


class Decision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    UNKNOWN = "unknown"
    UNCHECKED = "unchecked"


@dataclass(frozen=True)
class AgentRequest:
    """LLM-safe input for one generation.

    ``generation_messages`` should already contain the database schema and the
    user question.  ``schema`` and ``evidence`` are optional conveniences for
    custom prompt builders; no evaluation target belongs in this object.
    """

    db_name: str
    question: str
    generation_messages: Sequence[Message]
    database_path: str | Path | None = None
    schema: str = ""
    evidence: str = ""

    def __post_init__(self) -> None:
        if not self.db_name.strip():
            raise ValueError("db_name must not be empty")
        if not self.question.strip():
            raise ValueError("question must not be empty")
        if not self.generation_messages:
            raise ValueError("generation_messages must not be empty")

    @property
    def verification_question(self) -> str:
        """Question text sent to a checker, including public BIRD evidence."""

        return f"{self.question} {self.evidence}".strip() if self.evidence else self.question


@dataclass(frozen=True)
class AgentConfig:
    """Policy knobs shared by all four strategies."""

    max_correction_rounds: int = 1
    verifier_margin: float = 0.0
    correct_on_unknown: bool = True
    generation_options: Mapping[str, Any] = field(default_factory=dict)
    verification_options: Mapping[str, Any] = field(default_factory=dict)
    correction_options: Mapping[str, Any] = field(default_factory=dict)
    correction_policy: str = "verified"
    min_correction_confidence: float = 0.8
    feedback_max_rows: int = 5
    feedback_max_cell_chars: int = 160
    lp_focus_nodes: int = 3

    def __post_init__(self) -> None:
        if self.lp_focus_nodes < 0:
            raise ValueError("lp_focus_nodes must be non-negative")
        if self.max_correction_rounds < 0:
            raise ValueError("max_correction_rounds must be non-negative")
        if not math.isfinite(self.verifier_margin) or self.verifier_margin < 0:
            raise ValueError("verifier_margin must be non-negative")
        if self.correction_policy not in {"verified", "grounded"}:
            raise ValueError("correction_policy must be verified or grounded")
        if not math.isfinite(self.min_correction_confidence) or not 0 <= self.min_correction_confidence <= 1:
            raise ValueError("min_correction_confidence must be between zero and one")
        if self.feedback_max_rows < 0 or self.feedback_max_cell_chars < 1:
            raise ValueError("invalid execution feedback limits")


@dataclass(frozen=True)
class Assessment:
    decision: Decision
    verified: bool
    status: str
    score: float | None = None
    threshold: float | None = None
    feedback: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    checker_invoked: bool = False


@dataclass(frozen=True)
class TraceStep:
    """One JSON-serializable transition in an agent run."""

    phase: str
    round_index: int
    outcome: str
    sql: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentResult:
    strategy: str
    sql: str
    initial_sql: str
    selected_source: str
    status: str
    verified: bool
    is_correct: bool | None
    correction_rounds: int
    trace: tuple[TraceStep, ...]

    @property
    def final_sql(self) -> str:
        """Descriptive alias for runners that prefer ``final_sql``."""

        return self.sql

    @property
    def corrected(self) -> bool:
        return self.selected_source == "correction"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PromptBuilder(Protocol):
    def verification_messages(self, request: AgentRequest, sql: str) -> Sequence[Message]: ...

    def correction_messages(
        self,
        request: AgentRequest,
        sql: str,
        feedback: str,
    ) -> Sequence[Message]: ...


class DefaultPromptBuilder:
    """Continue the generation conversation with narrowly scoped requests."""

    @staticmethod
    def verification_messages(request: AgentRequest, sql: str) -> list[dict[str, str]]:
        return [
            *[dict(message) for message in request.generation_messages],
            {"role": "assistant", "content": sql},
            {
                "role": "user",
                "content": VERIFICATION_INSTRUCTION,
            },
        ]

    @staticmethod
    def correction_messages(
        request: AgentRequest,
        sql: str,
        feedback: str,
    ) -> list[dict[str, str]]:
        feedback_section = f"\n\nVerifier feedback:\n{feedback}" if feedback else ""
        return [
            *[dict(message) for message in request.generation_messages],
            {"role": "assistant", "content": sql},
            {
                "role": "user",
                "content": CORRECTION_INSTRUCTION + feedback_section,
            },
        ]


class NL2SQLAgent:
    """Generate, assess, and conservatively correct one SQL prediction.

    The initial prediction is the fallback.  A correction replaces it only
    after the candidate guard passes and the configured checker explicitly
    approves it.  In particular, Hero's optimistic legacy score cannot turn an
    unverified response into an approval.
    """

    def __init__(
        self,
        strategy: AgentStrategy | str,
        llm: LLMClient,
        *,
        verifier: VerifierClient | None = None,
        executor: SQLExecutor | None = None,
        config: AgentConfig | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        try:
            self.strategy = AgentStrategy(strategy)
        except ValueError as exc:
            choices = ", ".join(SUPPORTED_STRATEGIES)
            raise ValueError(f"unknown NL2SQL strategy {strategy!r}; choose one of: {choices}") from exc

        if self.strategy in {
            AgentStrategy.HERO_WITHOUT_LP_FEEDBACK,
            AgentStrategy.HERO_WITH_LP_FEEDBACK,
        } and verifier is None:
            raise ValueError(f"strategy {self.strategy.value!r} requires a verifier")

        self.llm = llm
        self.verifier = verifier
        self.executor = executor
        self.config = config or AgentConfig()
        self.prompt_builder = prompt_builder or DefaultPromptBuilder()
        if self.config.correction_policy == "grounded" and executor is None:
            raise ValueError("grounded correction requires a read-only executor")

    def run(self, request: AgentRequest, *, initial: InitialPrediction | None = None) -> AgentResult:
        trace: list[TraceStep] = []
        if initial is None:
            initial_content, generation_error, generation_metadata = self._complete(
                request.generation_messages,
                self.config.generation_options,
            )
            initial_sql = extract_sql(initial_content)
        else:
            initial_content, generation_error, generation_metadata = initial.sql, initial.error, initial.metadata
            initial_sql = initial.sql
        trace.append(
            TraceStep(
                phase="generate",
                round_index=0,
                outcome="error" if generation_error else ("generated" if initial_sql else "empty"),
                sql=initial_sql,
                details=_without_none(
                    {
                        "error": generation_error,
                        "response": initial_content,
                        "llm": generation_metadata or None,
                    }
                ),
            )
        )

        if generation_error:
            return self._result(
                sql=initial_sql,
                initial_sql=initial_sql,
                selected_source="initial",
                status="generation_failed",
                assessment=Assessment(Decision.UNKNOWN, False, "generation_failed"),
                correction_rounds=0,
                trace=trace,
            )

        if self.strategy is AgentStrategy.NO_CORRECTION:
            trace.append(
                TraceStep(
                    phase="select",
                    round_index=0,
                    outcome="initial",
                    sql=initial_sql,
                    details={"reason": "no_correction_strategy", "verified": False},
                )
            )
            return self._result(
                sql=initial_sql,
                initial_sql=initial_sql,
                selected_source="initial",
                status="no_correction",
                assessment=Assessment(Decision.UNCHECKED, False, "not_checked"),
                correction_rounds=0,
                trace=trace,
            )

        if self.config.correction_policy == "grounded":
            from src.nl2sql.grounded import GroundedCorrection

            return GroundedCorrection(self).run(request, initial_sql, trace)

        assessment = self._assess(request, initial_sql)
        initial_assessment = assessment
        trace.append(self._assessment_trace(assessment, initial_sql, 0))
        if assessment.decision is Decision.APPROVE:
            trace.append(
                TraceStep("select", 0, "initial", initial_sql, {"reason": "explicitly_approved"})
            )
            return self._result(
                sql=initial_sql,
                initial_sql=initial_sql,
                selected_source="initial",
                status="verified_initial",
                assessment=assessment,
                correction_rounds=0,
                trace=trace,
            )

        if assessment.decision is Decision.UNKNOWN and not self.config.correct_on_unknown:
            trace.append(
                TraceStep("select", 0, "initial", initial_sql, {"reason": "checker_unverified"})
            )
            return self._result(
                sql=initial_sql,
                initial_sql=initial_sql,
                selected_source="initial",
                status="fallback_initial_unverified",
                assessment=assessment,
                correction_rounds=0,
                trace=trace,
            )

        current_sql = initial_sql
        last_assessment = assessment
        attempted_rounds = 0
        for round_index in range(1, self.config.max_correction_rounds + 1):
            attempted_rounds = round_index
            feedback = self._feedback(last_assessment)
            messages = self.prompt_builder.correction_messages(request, current_sql, feedback)
            content, correction_error, correction_metadata = self._complete(
                messages,
                self.config.correction_options,
            )
            candidate_sql = extract_sql(content)
            trace.append(
                TraceStep(
                    phase="correct",
                    round_index=round_index,
                    outcome="error" if correction_error else ("generated" if candidate_sql else "empty"),
                    sql=candidate_sql,
                    details=_without_none(
                        {
                            "error": correction_error,
                            "response": content,
                            "llm": correction_metadata or None,
                            "verifier_feedback": feedback,
                        }
                    ),
                )
            )

            guard_ok, guard_details = self._guard_candidate(request, current_sql, candidate_sql)
            trace.append(
                TraceStep(
                    phase="guard",
                    round_index=round_index,
                    outcome="passed" if guard_ok else "rejected",
                    sql=candidate_sql,
                    details=guard_details,
                )
            )
            if not guard_ok:
                continue

            candidate_assessment = self._assess(request, candidate_sql)
            trace.append(self._assessment_trace(candidate_assessment, candidate_sql, round_index))
            if candidate_assessment.decision is Decision.APPROVE:
                trace.append(
                    TraceStep(
                        "select",
                        round_index,
                        "correction",
                        candidate_sql,
                        {"reason": "guarded_and_explicitly_approved"},
                    )
                )
                return self._result(
                    sql=candidate_sql,
                    initial_sql=initial_sql,
                    selected_source="correction",
                    status="verified_correction",
                    assessment=candidate_assessment,
                    correction_rounds=round_index,
                    trace=trace,
                )

            # A rejected but executable candidate is a useful basis for the
            # next correction.  It is never the fallback result by itself.
            current_sql = candidate_sql
            last_assessment = candidate_assessment

        fallback_status = (
            "fallback_initial_unverified"
            if initial_assessment.decision is Decision.UNKNOWN
            else "fallback_initial_rejected"
        )
        trace.append(
            TraceStep(
                phase="select",
                round_index=attempted_rounds,
                outcome="initial",
                sql=initial_sql,
                details={
                    "reason": "no_correction_was_explicitly_approved",
                    "initial_decision": initial_assessment.decision.value,
                    "last_candidate_decision": last_assessment.decision.value,
                },
            )
        )
        return self._result(
            sql=initial_sql,
            initial_sql=initial_sql,
            selected_source="initial",
            status=fallback_status,
            assessment=initial_assessment,
            correction_rounds=attempted_rounds,
            trace=trace,
        )

    def _assess(self, request: AgentRequest, sql: str) -> Assessment:
        if not sql:
            return Assessment(Decision.UNKNOWN, False, "empty_sql", feedback="The SQL is empty.")

        if self.strategy is AgentStrategy.PROMPT_VERIFIER:
            messages = self.prompt_builder.verification_messages(request, sql)
            response, error, metadata = self._complete(
                messages,
                self.config.verification_options,
            )
            if error:
                return Assessment(
                    Decision.UNKNOWN,
                    False,
                    "prompt_verifier_error",
                    feedback=f"Prompt verifier failed: {error}",
                    metadata=metadata,
                    checker_invoked=True,
                )
            verdict = parse_prompt_verdict(response)
            if verdict is Decision.UNKNOWN:
                return Assessment(
                    Decision.UNKNOWN,
                    False,
                    "ambiguous_prompt_verdict",
                    feedback=f"The prompt verifier returned an ambiguous verdict: {response!r}",
                    metadata=metadata,
                    checker_invoked=True,
                )
            return Assessment(
                verdict,
                True,
                "prompt_verified",
                feedback=f"Prompt verifier verdict: {verdict.value}.",
                metadata=metadata,
                checker_invoked=True,
            )

        assert self.verifier is not None
        try:
            response = self.verifier.verify(request.db_name, request.verification_question, sql)
        except Exception as exc:  # a remote verifier failure is not a rejection or approval
            return Assessment(
                Decision.UNKNOWN,
                False,
                "hero_error",
                feedback=f"Hero verifier failed: {type(exc).__name__}: {exc}",
                checker_invoked=True,
            )

        verified = _read_field(response, "verified") is True
        is_correct = _read_field(response, "is_correct")
        score = _as_float(_read_field(response, "score"))
        threshold = _as_float(_read_field(response, "threshold"))
        status = str(_read_field(response, "status") or "hero_response")
        error = _read_field(response, "error")
        raw = _read_field(response, "raw")
        metadata = _without_none(
            {
                "error": error,
                "http_status": _read_field(response, "http_status"),
                "attempts": _read_field(response, "attempts"),
            }
        )

        feedback = self._hero_feedback(status, score, threshold, error, raw)
        if not verified:
            return Assessment(
                Decision.UNKNOWN,
                False,
                status,
                score,
                threshold,
                feedback,
                metadata,
                checker_invoked=True,
            )

        if is_correct is not True and is_correct is not False:
            return Assessment(
                Decision.UNKNOWN,
                True,
                "hero_missing_verdict",
                score,
                threshold,
                feedback,
                metadata,
                checker_invoked=True,
            )

        if (
            self.config.verifier_margin > 0
            and score is not None
            and threshold is not None
            and abs(score - threshold) < self.config.verifier_margin
        ):
            return Assessment(
                Decision.UNKNOWN,
                True,
                "hero_low_confidence",
                score,
                threshold,
                feedback,
                metadata,
                checker_invoked=True,
            )

        decision = Decision.APPROVE if is_correct else Decision.REJECT
        return Assessment(
            decision,
            True,
            status,
            score,
            threshold,
            feedback,
            metadata,
            checker_invoked=True,
        )

    def _hero_feedback(
        self,
        status: str,
        score: float | None,
        threshold: float | None,
        error: Any,
        raw: Any,
    ) -> str:
        lines = [f"Hero status: {status}."]
        if score is not None:
            lines.append(f"Hero score: {score}.")
        if threshold is not None:
            lines.append(f"Decision threshold: {threshold}.")
        if error:
            lines.append(f"Verifier error: {error}.")

        if self.strategy is AgentStrategy.HERO_WITH_LP_FEEDBACK and isinstance(raw, Mapping):
            block = format_logical_plan_feedback(raw, focus_nodes=self.config.lp_focus_nodes)
            if block:
                lines.append(block)
        return "\n".join(lines)

    def _guard_candidate(
        self,
        request: AgentRequest,
        previous_sql: str,
        candidate_sql: str,
    ) -> tuple[bool, dict[str, Any]]:
        if not candidate_sql:
            return False, {"reason": "empty_candidate"}
        if _canonical_sql(candidate_sql) == _canonical_sql(previous_sql):
            return False, {"reason": "unchanged_candidate"}
        if not is_read_only_query(candidate_sql):
            return False, {"reason": "candidate_is_not_one_read_only_query"}

        if self.executor is None:
            return True, {"reason": "static_guard_passed", "execution_checked": False}
        if request.database_path is None:
            return False, {"reason": "database_path_required_for_execution_guard"}

        try:
            execution = self.executor.execute(request.database_path, candidate_sql)
        except Exception as exc:
            return False, {
                "reason": "execution_guard_error",
                "error": f"{type(exc).__name__}: {exc}",
            }

        ok = _execution_succeeded(execution)
        error = _read_field(execution, "error")
        error_type = _read_field(execution, "error_type")
        return ok, _without_none(
            {
                "reason": "execution_succeeded" if ok else "execution_failed",
                "execution_checked": True,
                "error": error,
                "error_type": error_type,
            }
        )

    def _feedback(self, assessment: Assessment) -> str:
        # LP details are already excluded by _hero_feedback for the no-feedback
        # strategy.  This single handoff therefore cannot accidentally leak LP.
        return assessment.feedback

    def _complete(
        self,
        messages: Sequence[Message],
        options: Mapping[str, Any],
    ) -> tuple[str, str | None, dict[str, Any]]:
        try:
            response = self.llm.complete(messages, **dict(options))
            if _read_field(response, "finish_reason") == "length":
                return "", "LLM response was truncated (finish_reason=length)", _llm_metadata(response)
            content = _read_field(response, "content")
            if content is None and isinstance(response, str):
                content = response
            if content is None:
                return "", "LLM response does not contain content", _llm_metadata(response)
            return str(content), None, _llm_metadata(response)
        except Exception as exc:
            return "", f"{type(exc).__name__}: {exc}", {}

    @staticmethod
    def _assessment_trace(assessment: Assessment, sql: str, round_index: int) -> TraceStep:
        return TraceStep(
            phase="check",
            round_index=round_index,
            outcome=assessment.decision.value,
            sql=sql,
            details=_without_none(
                {
                    "checker_invoked": assessment.checker_invoked,
                    "verified": assessment.verified,
                    "status": assessment.status,
                    "score": assessment.score,
                    "threshold": assessment.threshold,
                    "checker": dict(assessment.metadata) or None,
                }
            ),
        )

    def _result(
        self,
        *,
        sql: str,
        initial_sql: str,
        selected_source: str,
        status: str,
        assessment: Assessment,
        correction_rounds: int,
        trace: Sequence[TraceStep],
    ) -> AgentResult:
        is_correct: bool | None
        if assessment.decision is Decision.APPROVE:
            is_correct = True
        elif assessment.decision is Decision.REJECT:
            is_correct = False
        else:
            is_correct = None
        return AgentResult(
            strategy=self.strategy.value,
            sql=sql,
            initial_sql=initial_sql,
            selected_source=selected_source,
            status=status,
            verified=assessment.verified and assessment.decision in {Decision.APPROVE, Decision.REJECT},
            is_correct=is_correct,
            correction_rounds=correction_rounds,
            trace=tuple(trace),
        )


def create_agent(
    strategy: AgentStrategy | str,
    llm: LLMClient,
    **kwargs: Any,
) -> NL2SQLAgent:
    """Small factory used by configuration-driven runners."""

    return NL2SQLAgent(strategy, llm, **kwargs)


_FENCED_SQL_RE = re.compile(r"```(?:sqlite|sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_SQL_PREFIX_RE = re.compile(r"^\s*(?:sql(?:\s+query)?\s*:\s*)", re.IGNORECASE)
_VERDICT_RE = re.compile(r"^[\s`*\"']*(approve|reject)[\s.!`*\"']*$", re.IGNORECASE)
_MUTATING_WORDS = {
    "alter",
    "attach",
    "create",
    "delete",
    "detach",
    "drop",
    "insert",
    "pragma",
    "reindex",
    "replace",
    "truncate",
    "update",
    "vacuum",
}


def extract_sql(content: str) -> str:
    """Extract one SQL response while leaving SQL spelling intact."""

    text = (content or "").strip()
    fenced = _FENCED_SQL_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    text = _SQL_PREFIX_RE.sub("", text, count=1).strip()
    return text


def parse_prompt_verdict(content: str) -> Decision:
    """Parse only an unambiguous, instruction-following verifier verdict."""

    match = _VERDICT_RE.fullmatch(content or "")
    if not match:
        return Decision.UNKNOWN
    return Decision.APPROVE if match.group(1).lower() == "approve" else Decision.REJECT


_PLAN_INDENT = 2
_OPERATOR_RE = re.compile(r"[A-Za-z_]+")
_LP_HEADER = (
    "HeroSQL review hints: each logical-plan node carries a post-hoc score (higher = more consistent "
    "with the question). Scores are relative hints, not calibrated clause-error probabilities; "
    "start the review at the lowest-scoring nodes and keep every part of the SQL that matches the question."
)


def format_logical_plan_feedback(raw: Mapping[str, Any], *, focus_nodes: int = 3) -> str:
    """Render the whole logical plan and mark the nodes that deserve the closest review.

    ``raw`` is the Hero payload: the plan text (one operator per line, two spaces
    of indentation per level, root first), the post-order node properties and the
    post-hoc node scores.  The ``focus_nodes`` lowest-scoring nodes are listed
    first, so truncating a long plan never drops them, and the plan is printed
    verbatim with every line annotated by its node index and score.  When the plan
    text cannot be matched to the node list, the plan is printed unannotated and
    followed by the per-node scores.
    """

    plan = str(raw.get("logical_plan") or "").rstrip()
    properties = [str(item) for item in raw.get("node_properties") or []]
    scores = [_finite_float(item) for item in raw.get("node_scores") or []]
    nodes = [(index, prop, score) for index, (prop, score) in enumerate(zip(properties, scores))]
    scored = [node for node in nodes if node[2] is not None]
    if not plan and not scored:
        return ""

    focus = sorted(scored, key=lambda node: (node[2], node[0]))[: max(focus_nodes, 0)]
    rank = {index: position for position, (index, _, _) in enumerate(focus, start=1)}
    lines = [_LP_HEADER]
    if focus:
        lines.append("Nodes to review first (lowest scores):")
        for index, prop, score in focus:
            lines.append(f"  {rank[index]}. node {index}, score={score:.4f}: {prop[:1600]}")

    plan_lines = [line for line in plan.splitlines() if line.strip()]
    order = _plan_post_order(plan_lines, properties)
    if order is not None:
        legend = "every line ends with its node index and score"
        if focus:
            legend += "; <== REVIEW marks the nodes listed above"
        lines.append(f"Logical plan ({legend}):")
        for line, index in zip(plan_lines, order):
            note = f"  # node {index}"
            if scores[index] is not None:
                note += f", score={scores[index]:.4f}"
            if index in rank:
                note += f" <== REVIEW #{rank[index]}"
            lines.append(line.rstrip() + note)
        return "\n".join(lines)

    if plan:
        lines.append(f"Logical plan:\n{plan}")
    if scored:
        lines.append("Logical-plan node scores (node index in post-order):")
        for index, prop, score in scored:
            marker = f" <== REVIEW #{rank[index]}" if index in rank else ""
            lines.append(f"  node {index}, score={score:.4f}{marker}: {prop[:400]}")
    return "\n".join(lines)


def _plan_post_order(plan_lines: Sequence[str], properties: Sequence[str]) -> list[int] | None:
    """Post-order node index of every plan line, or ``None`` if the text does not fit the nodes."""

    if not plan_lines or len(plan_lines) != len(properties):
        return None
    depths = []
    for line in plan_lines:
        indent = len(line) - len(line.lstrip(" "))
        if indent % _PLAN_INDENT:
            return None
        depths.append(indent // _PLAN_INDENT)
    if depths[0] != 0 or any(depth > previous + 1 for previous, depth in zip(depths, depths[1:])):
        return None

    order = [0] * len(depths)
    finished = 0
    stack: list[int] = []
    for position, depth in enumerate(depths):
        while stack and depths[stack[-1]] >= depth:
            order[stack.pop()] = finished
            finished += 1
        stack.append(position)
    while stack:
        order[stack.pop()] = finished
        finished += 1

    for line, index in zip(plan_lines, order):
        if _operator_name(line) != _operator_name(properties[index]):
            return None
    return order


def _operator_name(text: str) -> str:
    match = _OPERATOR_RE.match(text.strip())
    name = match.group(0) if match else ""
    return name.replace("Jdbc", "").replace("Logical", "")


def is_read_only_query(sql: str) -> bool:
    """Conservative static guard for correction candidates.

    The injected executor remains the authoritative runtime guard.  This check
    cheaply rejects non-query output, multiple statements, and obvious writes.
    Quoted values and comments are removed before keyword inspection.
    """

    unquoted = _unquoted_sql(sql)
    statements = [part.strip() for part in unquoted.split(";") if part.strip()]
    if len(statements) != 1:
        return False
    words = re.findall(r"[A-Za-z_]+", statements[0].lower())
    if not words or words[0] not in {"select", "with"}:
        return False
    return not any(word in _MUTATING_WORDS for word in words)


def _unquoted_sql(sql: str) -> str:
    """Replace quoted strings/identifiers and comments with whitespace."""

    output: list[str] = []
    index = 0
    state: str | None = None
    while index < len(sql):
        char = sql[index]
        next_char = sql[index + 1] if index + 1 < len(sql) else ""

        if state is None:
            if char == "-" and next_char == "-":
                state = "line_comment"
                output.extend("  ")
                index += 2
                continue
            if char == "/" and next_char == "*":
                state = "block_comment"
                output.extend("  ")
                index += 2
                continue
            if char in {"'", '"', "`"}:
                state = char
                output.append(" ")
                index += 1
                continue
            if char == "[":
                state = "]"
                output.append(" ")
                index += 1
                continue
            output.append(char)
            index += 1
            continue

        output.append("\n" if char == "\n" else " ")
        if state == "line_comment":
            if char == "\n":
                state = None
            index += 1
            continue
        if state == "block_comment":
            if char == "*" and next_char == "/":
                output.append(" ")
                index += 2
                state = None
            else:
                index += 1
            continue
        if char == state:
            # SQL escapes a quote by doubling it.
            if next_char == state and state in {"'", '"', "`"}:
                output.append(" ")
                index += 2
            else:
                state = None
                index += 1
            continue
        index += 1
    return "".join(output)


def _canonical_sql(sql: str) -> str:
    return " ".join(sql.strip().rstrip(";").split()).casefold()


def _execution_succeeded(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    ok = _read_field(result, "ok")
    if ok is None:
        ok = _read_field(result, "success")
    return ok is True


def _read_field(value: Any, field_name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(field_name)
    return getattr(value, field_name, None)


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _finite_float(value: Any) -> float | None:
    number = _as_float(value)
    return number if number is not None and math.isfinite(number) else None


def _without_none(values: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _llm_metadata(response: Any) -> dict[str, Any]:
    """Keep reproducibility metadata without copying a provider's raw payload."""

    usage = _read_field(response, "usage")
    return _without_none(
        {
            "model": _read_field(response, "model"),
            "usage": dict(usage) if isinstance(usage, Mapping) else None,
            "finish_reason": _read_field(response, "finish_reason"),
            "response_id": _read_field(response, "response_id"),
            "reasoning_content": _read_field(response, "reasoning_content"),
        }
    )
