"""Command-line entry point for the integrated NL2SQL evaluation pipeline."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from src.nl2sql.agents import SUPPORTED_STRATEGIES, AgentConfig, AgentStrategy, NL2SQLAgent
from src.nl2sql.dataset import load_bird_dataset
from src.nl2sql.executor import ReadOnlySQLiteExecutor
from src.nl2sql.llm_client import RemoteLLMClient
from src.nl2sql.runner import NL2SQLRunner, RunnerStateError
from src.nl2sql.schema import SQLiteSchemaProvider
from src.nl2sql.scoring import SUPPORTED_COMPARATORS, BirdExecutionScorer
from src.nl2sql.verifier_client import HeroVerifierClient


_METHOD_LABELS = {
    AgentStrategy.NO_CORRECTION.value: "W/o self-correction",
    AgentStrategy.PROMPT_VERIFIER.value: "Prompt-based verifier",
    AgentStrategy.HERO_WITHOUT_LP_FEEDBACK.value: "HeroSQL w/o LP feedback",
    AgentStrategy.HERO_WITH_LP_FEEDBACK.value: "HeroSQL with LP feedback",
}
_HERO_STRATEGIES = frozenset(
    {
        AgentStrategy.HERO_WITHOUT_LP_FEEDBACK,
        AgentStrategy.HERO_WITH_LP_FEEDBACK,
    }
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.nl2sql",
        description="Run a resumable BIRD NL2SQL generation and execution-accuracy evaluation.",
    )
    parser.add_argument("--strategy", choices=SUPPORTED_STRATEGIES, default="no_correction")
    parser.add_argument("--model", help="Remote model name; defaults to OPENAI_MODEL_NAME.")
    parser.add_argument(
        "--base-url",
        help="OpenAI-compatible API base URL; defaults to OPENAI_API_BASE_URL/OPENAI_BASE_URL.",
    )
    parser.add_argument(
        "--api-key",
        help="API key (prefer OPENAI_API_KEY so it is not visible in the process list).",
    )
    parser.add_argument("--temperature", type=_finite_float, default=0.0)
    parser.add_argument("--max-tokens", type=_positive_int, default=512)
    parser.add_argument(
        "--verification-max-tokens",
        type=_positive_int,
        help="Prompt-verifier token budget; defaults to --max-tokens with thinking, otherwise at most 16.",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Set the local model's chat_template_kwargs.enable_thinking explicitly.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "xhigh"),
        help="Optional Qwen chat-template reasoning effort.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--llm-timeout", type=_positive_float, default=120.0)
    parser.add_argument("--llm-max-retries", type=_non_negative_int, default=2)
    parser.add_argument("--llm-backoff", type=_non_negative_float, default=1.0)

    parser.add_argument("--hero-url", default=None, help="Defaults to HERO_URL or localhost:9312/hero.")
    parser.add_argument("--hero-threshold", type=_probability, default=0.5)
    parser.add_argument("--hero-timeout", type=_positive_float, default=60.0)
    parser.add_argument("--hero-max-retries", type=_non_negative_int, default=2)
    parser.add_argument("--hero-backoff", type=_non_negative_float, default=1.0)

    parser.add_argument("--max-correction-rounds", type=_non_negative_int, default=1)
    parser.add_argument(
        "--correction-policy", choices=("verified", "grounded"), default="verified",
        help="grounded: diagnose concrete defects using execution, then compare the revision to the original.",
    )
    parser.add_argument("--min-correction-confidence", type=_probability, default=0.8)
    parser.add_argument("--feedback-max-rows", type=_non_negative_int, default=5)
    parser.add_argument("--feedback-max-cell-chars", type=_positive_int, default=160)
    parser.add_argument("--verifier-margin", type=_non_negative_float, default=0.0)
    parser.add_argument(
        "--correct-on-unknown",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Attempt correction after an unverified result; a correction still requires approval.",
    )

    parser.add_argument("--split", default="dev")
    parser.add_argument("--data-path", default="data/bird/dev/dev.json")
    parser.add_argument("--database-root", default="data/bird/dev/dev_databases")
    parser.add_argument(
        "--gold-sql-path",
        help=(
            "Optional BIRD <SQL>\\t<db_id> gold file, such as dev_gold.sql; "
            "defaults to the SQL field in --data-path."
        ),
    )
    parser.add_argument(
        "--comparator",
        choices=SUPPORTED_COMPARATORS,
        default="row_count_then_set",
        help=(
            "Result comparison policy. legacy_set reproduces the historical "
            "pure-set evaluator; safe-v1 keeps row_count_then_set."
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=_non_negative_int)
    selection.add_argument("--indices", nargs="+", type=_non_negative_int,
                           help="Evaluate these source indices, preserving their original identities.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--initial-predictions",
        help="Replay initial SQL from a matching run's predictions.jsonl for paired correction evaluation.",
    )

    parser.add_argument("--schema-sample-rows", type=_non_negative_int, default=5)
    parser.add_argument("--schema-max-insert-length", type=_positive_int, default=100)
    parser.add_argument("--query-timeout", type=_positive_float, default=120.0)
    parser.add_argument("--query-progress-steps", type=_positive_int, default=1_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    generation_options, verification_options = _completion_options(args)

    try:
        dataset = load_bird_dataset(
            args.data_path,
            args.database_root,
            gold_sql_path=args.gold_sql_path,
            split=args.split,
            limit=args.limit,
        )
        if args.indices is not None:
            indices = sorted(args.indices)
            if len(set(indices)) != len(indices) or any(index >= len(dataset) for index in indices):
                raise ValueError("indices must be distinct valid source indices")
            dataset = replace(dataset, examples=tuple(dataset.examples[index] for index in indices),
                              targets=tuple(dataset.targets[index] for index in indices))
        strategy = AgentStrategy(args.strategy)
        if strategy in _HERO_STRATEGIES:
            _validate_hero_dataset(dataset.split, dataset.database_root)
        llm = RemoteLLMClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            timeout_seconds=args.llm_timeout,
            max_retries=args.llm_max_retries,
            backoff_seconds=args.llm_backoff,
        )
        verifier = None
        if strategy in _HERO_STRATEGIES:
            verifier = HeroVerifierClient(
                url=args.hero_url,
                threshold=args.hero_threshold,
                timeout_seconds=args.hero_timeout,
                max_retries=args.hero_max_retries,
                backoff_seconds=args.hero_backoff,
            )

        executor = ReadOnlySQLiteExecutor(
            timeout_seconds=args.query_timeout,
            progress_steps=args.query_progress_steps,
        )
        agent_config = AgentConfig(
            max_correction_rounds=args.max_correction_rounds,
            verifier_margin=args.verifier_margin,
            correct_on_unknown=args.correct_on_unknown,
            generation_options=generation_options,
            verification_options=verification_options,
            correction_options=generation_options,
            correction_policy=args.correction_policy,
            min_correction_confidence=args.min_correction_confidence,
            feedback_max_rows=args.feedback_max_rows,
            feedback_max_cell_chars=args.feedback_max_cell_chars,
        )
        agent = NL2SQLAgent(
            strategy,
            llm,
            verifier=verifier,
            executor=executor,
            config=agent_config,
        )
        schema_provider = SQLiteSchemaProvider(
            sample_rows=args.schema_sample_rows,
            max_insert_length=args.schema_max_insert_length,
        )
        runner = NL2SQLRunner(
            dataset=dataset,
            agent=agent,
            output_dir=args.output_dir,
            schema_provider=schema_provider,
            scorer=BirdExecutionScorer(executor, comparator=args.comparator),
            resume=args.resume,
            manifest_metadata=_manifest_metadata(args, llm.model),
            progress=print,
            initial_predictions=args.initial_predictions,
        )
        artifacts = runner.run()
    except (FileNotFoundError, RunnerStateError, ValueError) as error:
        parser.error(str(error))

    print(artifacts.report_paths.markdown_path.read_text(encoding="utf-8"), end="")
    print(f"Manifest: {artifacts.manifest_path}")
    print(f"Predictions: {artifacts.predictions_path}")
    print(f"Summary: {artifacts.report_paths.json_path}")
    return 0


def _validate_hero_dataset(split: str, database_root: str) -> None:
    """Keep the runner aligned with Hero's current db_name-only service contract."""

    expected_root = (Path(__file__).resolve().parents[2] / "data/bird/dev/dev_databases").resolve()
    actual_root = Path(database_root).resolve()
    if split != "dev" or actual_root != expected_root:
        raise ValueError(
            "Hero strategies currently require split 'dev' and database root "
            f"{expected_root}, because the Hero service resolves db_name against that fixed root; "
            "use no_correction/prompt_verifier for other datasets"
        )


def _manifest_metadata(args: argparse.Namespace, resolved_model: str) -> dict[str, object]:
    generation_options, _ = _completion_options(args)
    grounded = args.correction_policy == "grounded"
    metadata: dict[str, object] = {
        "benchmark_profile": {
            "name": "grounded_v2" if grounded else "safe_v1",
            "legacy_behaviorally_equivalent": False,
            "legacy_evaluation_compatibility": bool(
                args.gold_sql_path and args.comparator == "legacy_set"
            ),
            "note": (
                "Execution-grounded diagnosis and independent candidate comparison; Hero is advisory."
                if grounded else
                "Uses the historical generation prompt and four comparable ablation labels, "
                "but conservatively requires explicit verification before selecting a correction."
            ),
        },
        "dataset": {"limit": args.limit, "indices": args.indices},
        "agent": {
            "display_method": _METHOD_LABELS[args.strategy],
            "unverified_policy": "independent_grounded_review" if grounded else "unknown_never_correct",
        },
        "llm": {
            "requested_model": args.model or os.getenv("OPENAI_MODEL_NAME"),
            "resolved_model": resolved_model,
            "generation_options": {**generation_options, "seed": args.seed},
        },
        "evaluation": {
            "failed_generation_in_denominator": True,
            "gold_visible_to_llm": False,
        },
    }
    if AgentStrategy(args.strategy) in _HERO_STRATEGIES:
        metadata["hero"] = {
            "decision_rule": (
                "advisory only; execution, concrete diagnosis and candidate comparison determine selection"
                if grounded else "verified is true and score > threshold"
            ),
            "threshold": args.hero_threshold,
        }
    return metadata


def _completion_options(args: argparse.Namespace) -> tuple[dict[str, object], dict[str, object]]:
    generation_options: dict[str, object] = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.seed is not None:
        generation_options["seed"] = args.seed
    template_options: dict[str, object] = {}
    if args.enable_thinking is not None:
        template_options["enable_thinking"] = args.enable_thinking
    if args.reasoning_effort is not None:
        template_options["reasoning_effort"] = args.reasoning_effort
    if template_options:
        generation_options["chat_template_kwargs"] = template_options
    verification_budget = args.verification_max_tokens
    if verification_budget is None:
        verification_budget = args.max_tokens if args.enable_thinking else min(args.max_tokens, 16)
    verification_options = {
        **generation_options,
        "temperature": 0.0,
        "max_tokens": verification_budget,
    }
    return generation_options, verification_options


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between zero and one")
    return parsed


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be finite")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
