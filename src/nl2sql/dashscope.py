"""DashScope transport options and explicit provenance for NL2SQL runs."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from src.nl2sql.supervised import ServiceUnavailable, SupervisedRunner
from src.nl2sql import cli
from src.nl2sql.runner import _redact_url, _secret_safe_fingerprint


@contextmanager
def configure(thinking_budget: int = 32768, runner_class=None):
    original_options = cli._completion_options
    original_runner = cli.NL2SQLRunner

    def options(args):
        generation, verification = original_options(args)
        for value in (generation, verification):
            template = value.pop("chat_template_kwargs", {})
            if template.get("reasoning_effort") is not None:
                raise ValueError("DashScope uses thinking_budget; omit --reasoning-effort")
            value["enable_thinking"] = template.get("enable_thinking", True)
            if value["enable_thinking"]:
                value["thinking_budget"] = thinking_budget
        return generation, verification

    class DashScopeRunner(SupervisedRunner):
        def __init__(self, **kwargs):
            metadata = dict(kwargs.get("manifest_metadata") or {})
            metadata["inference_backend"] = {
                "provider": "dashscope",
                "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "thinking_budget": thinking_budget,
                "thinking_budget_note": "Cloud thinking budget is distinct from local xhigh effort.",
            }
            kwargs["manifest_metadata"] = metadata
            super().__init__(**kwargs)

        def _evaluate_one(self, *args, **kwargs):
            record = super()._evaluate_one(*args, **kwargs)
            record["inference_backend"] = {
                "provider": "dashscope",
                "endpoint": _redact_url(self.agent.llm.endpoint),
                "endpoint_sha256": _secret_safe_fingerprint(self.agent.llm.endpoint),
                "model": self.agent.llm.model,
            }
            return record

    cli._completion_options = options
    cli.NL2SQLRunner = runner_class(DashScopeRunner) if runner_class else DashScopeRunner
    try:
        yield
    finally:
        cli._completion_options = original_options
        cli.NL2SQLRunner = original_runner


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--thinking-budget", type=int, default=32768)
    extra, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if extra.thinking_budget <= 0:
        raise ValueError("thinking budget must be positive")
    if "--resume" not in arguments:
        arguments.append("--resume")
    with configure(extra.thinking_budget):
        while True:
            try:
                return cli.main(arguments)
            except ServiceUnavailable as error:
                print(f"Service unavailable; case remains pending, retry in 60s: {error}", flush=True)
                time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
