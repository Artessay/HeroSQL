"""Small OpenAI-compatible chat-completions client for NL2SQL runs.

The client deliberately depends only on ``requests``.  This keeps remote model
providers interchangeable and makes the HTTP transport straightforward to fake
in unit tests.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import requests


_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from an OpenAI-compatible chat completion."""

    content: str
    model: str
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    response_id: str | None = None
    reasoning_content: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


class LLMClientError(RuntimeError):
    """Base class for remote LLM failures."""


class LLMTransportError(LLMClientError):
    """Raised when the remote LLM cannot be reached after retrying."""


class LLMHTTPError(LLMClientError):
    """Raised when the remote LLM returns a non-success HTTP response."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class LLMProtocolError(LLMClientError):
    """Raised when a successful HTTP response is not a chat completion."""


class RemoteLLMClient:
    """Call the OpenAI-compatible ``/chat/completions`` endpoint.

    ``session`` and ``sleep`` are injectable so callers can test retries without
    opening sockets or waiting in real time.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
        session: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        configured_model = model or os.getenv("OPENAI_MODEL_NAME")
        configured_base_url = (
            base_url
            or os.getenv("OPENAI_API_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        configured_api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")

        if not configured_model or not configured_model.strip():
            raise ValueError("Remote LLM model must be configured")
        if not configured_base_url or not configured_base_url.strip():
            raise ValueError("Remote LLM base URL must be configured")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if not math.isfinite(backoff_seconds) or backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")

        self.model = configured_model.strip()
        self.endpoint = self._chat_completions_endpoint(configured_base_url)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.session = session if session is not None else requests.Session()
        self.sleep = sleep

        request_headers = {"Content-Type": "application/json"}
        if configured_api_key:
            request_headers["Authorization"] = f"Bearer {configured_api_key}"
        if headers:
            request_headers.update(headers)
        self.headers = request_headers

    @staticmethod
    def _chat_completions_endpoint(base_url: str) -> str:
        normalized = base_url.strip().rstrip("/")
        if normalized.endswith("/chat/completions"):
            return normalized
        return f"{normalized}/chat/completions"

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        **generation_options: Any,
    ) -> LLMResponse:
        """Generate one assistant message while preserving OpenAI message shapes."""

        if isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("messages must be a non-empty sequence of mappings")
        if any(not isinstance(message, Mapping) for message in messages):
            raise TypeError("each message must be a mapping")

        options = dict(generation_options)
        requested_model = options.pop("model", self.model)
        if not isinstance(requested_model, str) or not requested_model.strip():
            raise ValueError("model must be a non-empty string")

        payload: dict[str, Any] = {
            "model": requested_model,
            "messages": [dict(message) for message in messages],
            **options,
        }
        response = self._post_with_retries(payload)
        data = self._json_object(response)
        return self._normalize_response(data, fallback_model=requested_model)

    def __call__(
        self,
        messages: Sequence[Mapping[str, Any]],
        **generation_options: Any,
    ) -> LLMResponse:
        return self.complete(messages, **generation_options)

    def _post_with_retries(self, payload: Mapping[str, Any]) -> Any:
        total_attempts = self.max_retries + 1
        for attempt in range(total_attempts):
            try:
                response = self.session.post(
                    self.endpoint,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt < self.max_retries:
                    self._backoff(attempt)
                    continue
                raise LLMTransportError(
                    f"Remote LLM request failed after {total_attempts} attempt(s): {exc}"
                ) from exc
            except requests.RequestException as exc:
                raise LLMTransportError(f"Remote LLM request failed: {exc}") from exc

            status_code = getattr(response, "status_code", None)
            if not isinstance(status_code, int):
                raise LLMProtocolError("Remote LLM response has no integer HTTP status")
            if 200 <= status_code < 300:
                return response
            if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._backoff(attempt)
                continue

            detail = self._response_error_detail(response)
            raise LLMHTTPError(
                status_code,
                f"Remote LLM returned HTTP {status_code}: {detail}",
            )

        raise AssertionError("unreachable")

    def _backoff(self, retry_index: int) -> None:
        self.sleep(self.backoff_seconds * (2**retry_index))

    @staticmethod
    def _json_object(response: Any) -> Mapping[str, Any]:
        try:
            data = response.json()
        except (TypeError, ValueError) as exc:
            raise LLMProtocolError("Remote LLM returned invalid JSON") from exc
        if not isinstance(data, Mapping):
            raise LLMProtocolError("Remote LLM JSON response must be an object")
        return data

    @staticmethod
    def _normalize_response(data: Mapping[str, Any], *, fallback_model: str) -> LLMResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise LLMProtocolError("Remote LLM response is missing choices[0]")

        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
            raise LLMProtocolError("Remote LLM response is missing assistant message content")

        response_model = data.get("model")
        if not isinstance(response_model, str) or not response_model:
            response_model = fallback_model
        usage = data.get("usage", {})
        normalized_usage = dict(usage) if isinstance(usage, Mapping) else {}
        finish_reason = choice.get("finish_reason")
        response_id = data.get("id")
        content = message["content"]
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        reasoning_content = reasoning if isinstance(reasoning, str) else None
        # Qwen's opening <think> can be part of the generation prompt, leaving
        # only the closing tag in content when vLLM has no reasoning parser.
        # Preserve SQL string literals containing that tag in ordinary answers.
        stripped = content.lstrip()
        closing_on_own_line = re.search(r"(?m)^\s*</think>\s*$", content) is not None
        if "</think>" in content and (stripped.startswith("<think>") or closing_on_own_line):
            thought, content = content.split("</think>", 1)
            reasoning_content = thought.strip().removeprefix("<think>").strip()
            content = content.strip()
        elif stripped.startswith("<think>"):
            raise LLMProtocolError("Remote LLM returned an unfinished thinking block")

        return LLMResponse(
            content=content,
            model=response_model,
            usage=normalized_usage,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            response_id=response_id if isinstance(response_id, str) else None,
            reasoning_content=reasoning_content,
            raw=dict(data),
        )

    @staticmethod
    def _response_error_detail(response: Any) -> str:
        try:
            body = response.json()
        except (TypeError, ValueError):
            body = None

        if isinstance(body, Mapping):
            error = body.get("error")
            if isinstance(error, Mapping) and isinstance(error.get("message"), str):
                return error["message"]
            if isinstance(error, str):
                return error
            if isinstance(body.get("detail"), str):
                return body["detail"]

        text = getattr(response, "text", "")
        if isinstance(text, str) and text.strip():
            return text.strip()[:500]
        return "no response detail"


__all__ = [
    "LLMClientError",
    "LLMHTTPError",
    "LLMProtocolError",
    "LLMResponse",
    "LLMTransportError",
    "RemoteLLMClient",
]
