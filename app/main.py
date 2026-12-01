"""FastAPI app with concurrency limiting, timeout, and graceful shutdown.
The endpoint is asynchronous and returns the raw JSON result from the heavy process.
All comments and docstrings are in English.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request

from config import (
    MAX_WORKERS,
    MAX_CONCURRENT,
    REQUEST_TIMEOUT_SECONDS,
    QUEUE_WAIT_TIMEOUT_SECONDS,
)
from schemas.hero_request import HeroRequest
from services.semantic_checker import SemanticChecker
from src.analyzer import CalciteDependencyError, CalciteProtocolError

# Configure basic logging for the application
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("app")

semantic_checker = SemanticChecker()
def run_process(db_name: str, question: str, sql: str) -> Dict[str, Any]:
    return semantic_checker(db_name, question, sql)

async def lifespan(app: FastAPI):
    """Application lifespan to initialize and gracefully shutdown resources.

    - Creates a ThreadPoolExecutor with configurable max_workers.
    - Creates an asyncio.Semaphore to limit concurrent requests entering processing.
    - Shuts down the executor on app stop, waiting for in-flight tasks to finish.
    """
    # Initialize resources
    executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="processor")
    limiter = asyncio.Semaphore(MAX_CONCURRENT)

    # Store on app state for access in handlers
    app.state.executor = executor
    app.state.limiter = limiter
    app.state.accepting = True  # flag to indicate if new tasks should be accepted

    logger.info(
        "App starting with max_workers=%s, max_concurrent=%s, req_timeout=%.3fs, queue_wait_timeout=%.3fs",
        MAX_WORKERS,
        MAX_CONCURRENT,
        REQUEST_TIMEOUT_SECONDS,
        QUEUE_WAIT_TIMEOUT_SECONDS,
    )

    try:
        yield
    finally:
        # Stop accepting new tasks and wait for ongoing jobs to complete
        app.state.accepting = False
        logger.info("App shutting down: waiting for in-flight tasks to complete...")
        executor.shutdown(wait=True, cancel_futures=False)
        logger.info("Executor shutdown complete.")


app = FastAPI(title="FastAPI Process Server", version="1.0.0", lifespan=lifespan)


@app.get("/hero/metadata")
async def hero_metadata_endpoint() -> Dict[str, Any]:
    """Return the immutable verifier identity loaded by this process."""

    return semantic_checker.identity_metadata()


@app.post("/hero")
async def process_endpoint(request: Request, payload: HeroRequest) -> Dict[str, Any]:
    """Process the incoming request using a heavy, blocking function.

    Concurrency control is enforced with a semaphore, using a short queue wait timeout.
    The heavy function runs in a thread pool executor and is guarded by a per-request timeout.
    """
    # Generate or reuse request id for tracing
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex

    # Basic overload protection if shutdown is in progress
    if not request.app.state.accepting:
        logger.warning("[rid=%s] Server shutting down, rejecting new request", request_id)
        raise HTTPException(status_code=503, detail="Server is busy, please retry later.")

    start = time.monotonic()
    logger.info("[rid=%s] Received /hero request", request_id)

    acquired = False
    try:
        # Attempt to acquire semaphore quickly; if queued too long, fail fast with 503
        await asyncio.wait_for(request.app.state.limiter.acquire(), timeout=QUEUE_WAIT_TIMEOUT_SECONDS)
        acquired = True
    except asyncio.TimeoutError:
        logger.warning(
            "[rid=%s] Busy: failed to acquire semaphore within %.3fs",
            request_id,
            QUEUE_WAIT_TIMEOUT_SECONDS,
        )
        raise HTTPException(status_code=503, detail="Server is busy, please retry later.")

    try:
        loop = asyncio.get_running_loop()
        # Prepare callable for executor; keep the web thread non-blocking
        callable_fn = lambda: run_process(payload.db_name, payload.question, payload.sql)

        # Execute with hard timeout
        result: Dict[str, Any] = await asyncio.wait_for(
            loop.run_in_executor(request.app.state.executor, callable_fn),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        duration = time.monotonic() - start
        logger.info("[rid=%s] Completed in %.3fs", request_id, duration)
        # Return raw dict without wrapping as required
        return result
    except asyncio.TimeoutError:
        duration = time.monotonic() - start
        logger.error("[rid=%s] Timeout after %.3fs", request_id, duration)
        raise HTTPException(status_code=504, detail="Processing timeout exceeded.")
    except CalciteProtocolError as exc:
        logger.error("[rid=%s] Invalid response from logical-plan service: %s", request_id, exc)
        raise HTTPException(
            status_code=502,
            detail="Logical-plan service returned an invalid response.",
        ) from exc
    except CalciteDependencyError as exc:
        logger.error("[rid=%s] Logical-plan service unavailable: %s", request_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Logical-plan service is unavailable. Please retry later.",
        ) from exc
    except Exception as exc:
        # Log internal error details, return a generic message
        logger.exception("[rid=%s] Internal error: %s", request_id, exc)
        raise HTTPException(status_code=500, detail="Internal server error.")
    finally:
        # Always release limiter if it was acquired
        if acquired:
            request.app.state.limiter.release()
