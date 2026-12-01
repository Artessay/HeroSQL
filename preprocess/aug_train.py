"""AST-driven sub-SQL negative augmentation with execution-based filtering.

Implements Section "AST-driven Sub-SQL Augmentation Strategy" of the paper:

1. Start from valid SQL ``s+`` (candidates whose status is ``Success``, i.e.
   their execution result equals that of the gold SQL).
2. Apply one AST-level transformation ``T`` (operator inversion, identifier
   substitution, constant replacement or aggregation mutation) to obtain
   ``s- = T(s+)``.
3. Execute ``s-`` on the reference database and keep it only if it executes
   successfully, its result differs from the gold result
   (``Exec(s-) != Exec(s+) = Exec(s*)``), it is not a duplicate of an existing
   candidate of the same question, and a logical plan can be built for it.

Negatives are added until the requested negative-to-positive ratio is reached.
Every accepted sample records its rule, source sample and perturbed fragment,
and rejection statistics are written next to the dataset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import random
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from tqdm import tqdm

from src.analyzer import LogicalAnalyzer
from src.analyzer.calcite_client import CalciteDependencyError
from src.dataset.repository import align_records_and_graphs
from src.dataset.sample_identity import with_record_identity
from src.utils import seed_everything
from src.utils.ast_augment import RULES, ASTMutator, DatabaseSchema, DatabaseValueSampler
from src.utils.sql_dialect import parse_sql, render_sql
from src.utils.sql_utils import SqlUtils


logger = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")


@dataclass(frozen=True)
class ExecutionResult:
    status: str  # ok | error | timeout | too_large
    rows: list | None = None


def execute_with_limits(db_path: str, sql: str, timeout_seconds: float, max_rows: int) -> ExecutionResult:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    deadline = time.monotonic() + timeout_seconds
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cursor = connection.execute(sql)
        rows = []
        while True:
            batch = cursor.fetchmany(10_000)
            if not batch:
                break
            rows.extend(batch)
            if len(rows) > max_rows:
                return ExecutionResult("too_large")
        return ExecutionResult("ok", rows)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error):
            return ExecutionResult("timeout")
        return ExecutionResult("error")
    except Exception:
        return ExecutionResult("error")
    finally:
        connection.close()


def canonical_sql(sql: str) -> str:
    try:
        sql = render_sql(parse_sql(sql))
    except Exception:
        pass
    return " ".join(sql.strip().rstrip(";").split()).lower()


@dataclass
class Outcome:
    record: dict | None = None
    plan: object | None = None
    rule: str | None = None
    reasons: Counter = field(default_factory=Counter)


class NegativeAugmenter:
    def __init__(
        self,
        *,
        seed: int,
        max_attempts: int,
        timeout_seconds: float,
        max_rows: int,
        existing_sql: dict[str, set[str]],
    ) -> None:
        self.seed = seed
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows
        self.existing_sql = existing_sql
        self.analyzer = LogicalAnalyzer()
        self._mutators: dict[str, ASTMutator] = {}
        self._gold: dict[tuple[str, str], ExecutionResult] = {}
        self._lock = threading.Lock()

    def mutator(self, db_path: str) -> ASTMutator:
        with self._lock:
            mutator = self._mutators.get(db_path)
        if mutator is None:
            resolved = self.analyzer.check_valid_path(db_path)
            mutator = ASTMutator(DatabaseSchema.from_sqlite(resolved), DatabaseValueSampler(resolved))
            with self._lock:
                mutator = self._mutators.setdefault(db_path, mutator)
        return mutator

    def gold_result(self, db_path: str, gold_sql: str) -> ExecutionResult:
        key = (db_path, gold_sql)
        with self._lock:
            cached = self._gold.get(key)
        if cached is None:
            cached = execute_with_limits(
                self.analyzer.check_valid_path(db_path), gold_sql, self.timeout_seconds, self.max_rows
            )
            with self._lock:
                cached = self._gold.setdefault(key, cached)
        return cached

    def __call__(self, record: dict) -> Outcome:
        outcome = Outcome()
        gold = self.gold_result(record["db_path"], record["gold"])
        if gold.status != "ok":
            outcome.reasons[f"gold_{gold.status}"] += 1
            return outcome

        db_path = self.analyzer.check_valid_path(record["db_path"])
        mutator = self.mutator(record["db_path"])
        rng = random.Random(f"{self.seed}:{record['sample_id']}")
        existing = self.existing_sql.get(record["split_group_id"], set())
        tried: set[str] = set()
        for _ in range(self.max_attempts):
            mutation = mutator.mutate(record["pred"], rng)
            if mutation is None:
                outcome.reasons["no_applicable_rule"] += 1
                return outcome
            key = canonical_sql(mutation.sql)
            if key in tried or key in existing:
                outcome.reasons["duplicate"] += 1
                continue
            tried.add(key)

            result = execute_with_limits(db_path, mutation.sql, self.timeout_seconds, self.max_rows)
            if result.status != "ok":
                outcome.reasons[f"execution_{result.status}"] += 1
                continue
            if SqlUtils.is_result_euqal(result.rows, gold.rows):
                outcome.reasons["same_result_as_gold"] += 1
                continue
            try:
                plan = self.analyzer.get_query_plan(record["db_path"], mutation.sql)
            except CalciteDependencyError as error:
                # e.g. Calcite cannot encode a non-Latin constant; the service
                # answers 500 for this query only, so the candidate is skipped.
                # A service outage must still abort the run.
                if self.analyzer.calcite_client.fetch_metadata().status != "available":
                    raise
                logger.debug("Plan service error for %s: %s", mutation.sql, error)
                outcome.reasons["plan_service_error"] += 1
                continue
            if plan is None:
                outcome.reasons["no_logical_plan"] += 1
                continue

            negative = dict(record)
            negative["pred"] = mutation.sql
            negative["status"] = "Semantic Error"
            negative["candidate_index"] = None
            negative["augmentation"] = {
                "rule": mutation.rule,
                "source_sample_id": record["sample_id"],
                "original_fragment": mutation.original_fragment,
                "mutated_fragment": mutation.mutated_fragment,
                "verified_by_execution": True,
            }
            outcome.record = negative
            outcome.plan = plan
            outcome.rule = mutation.rule
            return outcome
        outcome.reasons["exhausted"] += 1
        return outcome


def run(
    mode: str,
    *,
    source: str = "all",
    output: str = "aug",
    neg_ratio: float = 1.0,
    seed: int = 2025,
    max_attempts: int = 8,
    timeout_seconds: float = 30.0,
    max_rows: int = 100_000,
    workers: int = 32,
    limit: int | None = None,
) -> dict:
    seed_everything(seed)

    with open(PROCESSED_DIR / f"{source}-{mode}-eval.json", "r") as f:
        data_list = json.load(f)
    graph_list = torch.load(PROCESSED_DIR / f"{source}-{mode}-plan.pt", weights_only=False)
    aligned = align_records_and_graphs(data_list, graph_list)
    data_list = [data for data, _ in aligned]
    graph_list = [graph for _, graph in aligned]
    if limit is not None:
        data_list, graph_list = data_list[:limit], graph_list[:limit]

    positives = [data for data in data_list if data["status"] == "Success"]
    num_negatives = len(data_list) - len(positives)
    target = round(neg_ratio * len(positives)) - num_negatives
    if target < 0:
        raise ValueError(
            f"neg_ratio={neg_ratio} is below the existing ratio "
            f"{num_negatives / max(len(positives), 1):.2f}"
        )
    print(f"[{mode}] records={len(data_list)} positives={len(positives)} "
          f"negatives={num_negatives} augmentation_target={target}")

    existing_sql: dict[str, set[str]] = defaultdict(set)
    for data in data_list:
        existing_sql[data["split_group_id"]].add(canonical_sql(data["pred"]))

    augmenter = NegativeAugmenter(
        seed=seed,
        max_attempts=max_attempts,
        timeout_seconds=timeout_seconds,
        max_rows=max_rows,
        existing_sql=existing_sql,
    )

    seeds = list(positives)
    random.Random(seed).shuffle(seeds)

    aug_data_list, aug_graph_list = [], []
    reasons: Counter = Counter()
    accepted_rules: Counter = Counter()
    processed = 0
    progress = tqdm(total=target, desc=f"Augmenting {mode}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        while len(aug_data_list) < target and processed < len(seeds):
            remaining = target - len(aug_data_list)
            chunk = seeds[processed: processed + max(2 * remaining, 4 * workers)]
            processed += len(chunk)
            # pool.map preserves seed order, so the selection is deterministic.
            for outcome in pool.map(augmenter, chunk):
                reasons.update(outcome.reasons)
                if outcome.record is None or len(aug_data_list) >= target:
                    continue
                group = outcome.record["split_group_id"]
                key = canonical_sql(outcome.record["pred"])
                if key in existing_sql[group]:
                    reasons["duplicate_within_question"] += 1
                    continue
                existing_sql[group].add(key)

                negative = dict(outcome.record)
                negative["augmentation_index"] = len(aug_data_list)
                negative = with_record_identity(negative, refresh_sample_id=True)
                outcome.plan.sample_id = negative["sample_id"]
                aug_data_list.append(negative)
                aug_graph_list.append(outcome.plan)
                accepted_rules[outcome.rule] += 1
                progress.update(1)
    progress.close()

    if len(aug_data_list) < target:
        logger.warning("Only %d of %d negatives could be generated", len(aug_data_list), target)

    total_data_list = data_list + aug_data_list
    total_graph_list = graph_list + aug_graph_list
    indices = list(range(len(total_data_list)))
    random.Random(seed).shuffle(indices)
    total_data_list = [total_data_list[i] for i in indices]
    total_graph_list = [total_graph_list[i] for i in indices]

    ratio_suffix = "" if neg_ratio == 1.0 else str(neg_ratio)
    prefix = PROCESSED_DIR / f"{output}{ratio_suffix}-{mode}"
    with open(f"{prefix}-eval.json", "w") as f:
        json.dump(total_data_list, f, indent=4)
    torch.save(total_graph_list, f"{prefix}-plan.pt")

    stats = {
        "mode": mode,
        "source": source,
        "neg_ratio": neg_ratio,
        "seed": seed,
        "max_attempts": max_attempts,
        "timeout_seconds": timeout_seconds,
        "max_rows": max_rows,
        "rules": list(RULES),
        "num_original_records": len(data_list),
        "num_original_positives": len(positives),
        "num_original_negatives": num_negatives,
        "augmentation_target": target,
        "num_augmented": len(aug_data_list),
        "num_seed_queries_processed": processed,
        "accepted_by_rule": dict(accepted_rules),
        "rejection_reasons": dict(reasons),
        "num_total_records": len(total_data_list),
    }
    with open(f"{prefix}-stats.json", "w") as f:
        json.dump(stats, f, indent=4)
    print(json.dumps(stats, indent=2))
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", nargs="+", default=["train", "dev"])
    parser.add_argument("--source", default="all")
    parser.add_argument("--output", default="aug")
    parser.add_argument("--neg-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None, help="Debug: only use the first N records")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    for mode in args.modes:
        run(
            mode,
            source=args.source,
            output=args.output,
            neg_ratio=args.neg_ratio,
            seed=args.seed,
            max_attempts=args.max_attempts,
            timeout_seconds=args.timeout_seconds,
            max_rows=args.max_rows,
            workers=args.workers,
            limit=args.limit,
        )
