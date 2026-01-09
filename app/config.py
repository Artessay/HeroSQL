"""
Application configuration loaded from environment variables.
This module avoids heavy dependencies and uses os.getenv with sane defaults.
"""
from __future__ import annotations

import os


def _get_int(name: str, default: int, minimum: int | None = None) -> int:
    """Fetch an integer from environment variables with a default and optional minimum.
    Falls back to default if parsing fails.
    """
    raw = os.getenv(name)
    try:
        value = int(raw) if raw is not None else int(default)
    except Exception:
        value = int(default)
    if minimum is not None and value < minimum:
        value = minimum
    return value


def _get_float(name: str, default: float, minimum: float | None = None) -> float:
    """Fetch a float from environment variables with a default and optional minimum.
    Falls back to default if parsing fails.
    """
    raw = os.getenv(name)
    try:
        value = float(raw) if raw is not None else float(default)
    except Exception:
        value = float(default)
    if minimum is not None and value < minimum:
        value = minimum
    return value


# Reasonable defaults targeting typical container instances
_DEFAULT_MAX_WORKERS = max(2, (os.cpu_count() or 2))

# Thread pool size for CPU-bound heavy process
MAX_WORKERS: int = _get_int("MAX_WORKERS", _DEFAULT_MAX_WORKERS, minimum=1)

# Max number of concurrent requests allowed to enter processing section
# Typically set to a value around MAX_WORKERS.
MAX_CONCURRENT: int = _get_int("MAX_CONCURRENT", _DEFAULT_MAX_WORKERS, minimum=1)

# Hard processing timeout per request (seconds). If exceeded -> 504.
REQUEST_TIMEOUT_SECONDS: float = _get_float("REQUEST_TIMEOUT_SECONDS", 30.0, minimum=0.1)

# Queue wait timeout to acquire concurrency limiter (seconds). If exceeded -> 503.
QUEUE_WAIT_TIMEOUT_SECONDS: float = _get_float("QUEUE_WAIT_TIMEOUT_SECONDS", 0.1, minimum=0.0)


__all__ = [
    "MAX_WORKERS",
    "MAX_CONCURRENT",
    "REQUEST_TIMEOUT_SECONDS",
    "QUEUE_WAIT_TIMEOUT_SECONDS",
]
