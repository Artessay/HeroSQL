"""Resume NL2SQL runs after service outages without committing failed requests.

This operational wrapper keeps the generation/scoring implementation and its
manifest fingerprint intact. Model mistakes, SQL errors, length limits and
query-specific Calcite skips still count as benchmark outcomes.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from src.nl2sql import cli
from src.nl2sql.runner import NL2SQLRunner


class ServiceUnavailable(RuntimeError):
    """The current case must remain pending until its dependency recovers."""


def infrastructure_failures(record: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    for step in record.get("agent", {}).get("trace", ()):
        details = step.get("details", {})
        error = str(details.get("error") or "")
        if error.startswith(("LLMTransportError:", "LLMHTTPError:", "LLMProtocolError:")):
            failures.append(f"{step['phase']}: {error}")
        if step.get("phase") != "check":
            continue
        status = str(details.get("status") or "")
        if (
            status == "http_422"
            and len(step.get("sql") or "") > 8192
            and "string_too_long" in str(details.get("checker", {}).get("error", ""))
        ):
            # The local Hero API rejects SQL above 8192 characters. This is a
            # candidate-specific input limit (e.g. spilled reasoning), not a
            # service outage. Keep the case in the evaluation denominator.
            continue
        if status == "prompt_verifier_error":
            # A token limit is an observed model outcome, not an outage.
            if details.get("checker", {}).get("finish_reason") != "length":
                failures.append("check: prompt_verifier_error")
        elif status in {"hero_error", "timeout", "transport_error", "invalid_response"} or status.startswith("http_"):
            failures.append(f"check: {status}")
    return failures


class SupervisedRunner(NL2SQLRunner):
    def _build_manifest(self) -> dict[str, Any]:
        manifest = super()._build_manifest()
        hero = manifest.get("hero", {})
        if hero.get("enabled") and hero.get("identity", {}).get("status") != "available":
            raise ServiceUnavailable("Hero/Calcite identity is unavailable; resume remains pending")
        return manifest

    def _evaluate_one(self, example, target, schema_cache):
        record = super()._evaluate_one(example, target, schema_cache)
        failures = infrastructure_failures(record)
        if failures:
            raise ServiceUnavailable(f"{example.example_id}: {'; '.join(failures)}")
        return record


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--resume" not in arguments:
        arguments.append("--resume")
    original_runner = cli.NL2SQLRunner
    cli.NL2SQLRunner = SupervisedRunner
    try:
        while True:
            try:
                return cli.main(arguments)
            except ServiceUnavailable as error:
                timestamp = datetime.now(timezone.utc).isoformat()
                print(
                    f"[{timestamp}] Service unavailable; current case was not committed. "
                    f"Retrying in 60 seconds: {error}",
                    flush=True,
                )
                time.sleep(60)
    finally:
        cli.NL2SQLRunner = original_runner


if __name__ == "__main__":
    raise SystemExit(main())
