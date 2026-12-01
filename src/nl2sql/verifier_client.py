"""HTTP client for the Hero semantic verifier service."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests


_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_METADATA_PROBE_TIMEOUT_SECONDS = 5.0
_SQLPLAN_RUNTIME_CLASS = "edu.rihong.sqlplan.SqlPlanApplication"


@dataclass(frozen=True)
class HeroMetadataResult:
    """Best-effort result from the optional Hero identity endpoint."""

    status: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    http_status: int | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": self.status,
            "metadata": dict(self.metadata),
        }
        if self.reason is not None:
            result["reason"] = self.reason
        if self.http_status is not None:
            result["http_status"] = self.http_status
        if self.error_type is not None:
            result["error_type"] = self.error_type
        return result


@dataclass(frozen=True)
class VerificationResult:
    """Normalized verifier decision.

    ``is_correct`` can only be true when Hero explicitly reports
    ``verified=true`` and supplies a valid score strictly above the threshold.
    """

    verified: bool
    is_correct: bool
    score: float | None
    threshold: float
    status: str
    error: str | None = None
    http_status: int | None = None
    attempts: int = 1
    logical_plan: str | None = None
    node_scores: tuple[float, ...] = ()
    node_properties: tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def correct(self) -> bool:
        """Compatibility alias for callers that prefer ``correct``."""

        return self.is_correct


class HeroVerifierClient:
    """Call Hero and convert all dependency failures to explicit unverified results."""

    def __init__(
        self,
        *,
        url: str | None = None,
        threshold: float = 0.5,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        backoff_seconds: float = 1.0,
        session: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        configured_url = url or os.getenv("HERO_URL") or "http://localhost:9312/hero"
        if not configured_url or not configured_url.strip():
            raise ValueError("Hero URL must be configured")
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise TypeError("threshold must be a number")
        if not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
            raise ValueError("threshold must be between zero and one")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if not math.isfinite(backoff_seconds) or backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")

        self.url = configured_url.strip()
        self.metadata_url = self._metadata_url(self.url)
        self.threshold = float(threshold)
        self.timeout_seconds = float(timeout_seconds)
        self.metadata_timeout_seconds = min(
            self.timeout_seconds,
            _METADATA_PROBE_TIMEOUT_SECONDS,
        )
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.session = session if session is not None else requests.Session()
        self.sleep = sleep
        self.headers = {"Content-Type": "application/json", **dict(headers or {})}

    def fetch_metadata(self) -> HeroMetadataResult:
        """Read verifier identity without preventing a run when it is unavailable.

        Metadata probing is intentionally single-attempt and capped at five
        seconds. Older Hero services do not expose this endpoint, so HTTP
        errors, transport failures, and malformed payloads are returned as
        explicit status objects instead of exceptions.
        """

        try:
            response = self.session.get(
                self.metadata_url,
                headers=self.headers,
                timeout=self.metadata_timeout_seconds,
            )
        except requests.RequestException as exc:
            return HeroMetadataResult(
                status="unavailable",
                reason="transport_error",
                error_type=type(exc).__name__,
            )
        except Exception as exc:
            return HeroMetadataResult(
                status="unavailable",
                reason="client_error",
                error_type=type(exc).__name__,
            )

        status_code = getattr(response, "status_code", None)
        if not isinstance(status_code, int):
            return HeroMetadataResult(
                status="unknown",
                reason="invalid_http_status",
            )
        if not 200 <= status_code < 300:
            reason = (
                "metadata_endpoint_not_found"
                if status_code in {404, 405}
                else "metadata_http_error"
            )
            return HeroMetadataResult(
                status="unavailable",
                reason=reason,
                http_status=status_code,
            )

        try:
            data = response.json()
        except (TypeError, ValueError) as exc:
            return HeroMetadataResult(
                status="unknown",
                reason="invalid_json",
                http_status=status_code,
                error_type=type(exc).__name__,
            )
        if not isinstance(data, Mapping):
            return HeroMetadataResult(
                status="unknown",
                reason="invalid_payload",
                http_status=status_code,
            )

        metadata, error_field = self._normalize_metadata(data)
        if metadata is None:
            return HeroMetadataResult(
                status="unknown",
                reason=f"invalid_metadata:{error_field}",
                http_status=status_code,
            )
        return HeroMetadataResult(
            status="available",
            metadata=metadata,
            http_status=status_code,
        )

    def verify(self, db_name: str, question: str, sql: str) -> VerificationResult:
        """Verify one SQL candidate without treating dependency failures as correct."""

        payload = {
            "db_name": self._required_text(db_name, "db_name"),
            "question": self._required_text(question, "question"),
            "sql": self._required_text(sql, "sql"),
        }
        total_attempts = self.max_retries + 1

        for attempt in range(total_attempts):
            attempts = attempt + 1
            try:
                response = self.session.post(
                    self.url,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout_seconds,
                )
            except requests.Timeout as exc:
                if attempt < self.max_retries:
                    self._backoff(attempt)
                    continue
                return self._unverified(
                    status="timeout",
                    error=f"Hero request timed out after {attempts} attempt(s): {exc}",
                    attempts=attempts,
                )
            except requests.ConnectionError as exc:
                if attempt < self.max_retries:
                    self._backoff(attempt)
                    continue
                return self._unverified(
                    status="transport_error",
                    error=f"Hero request failed after {attempts} attempt(s): {exc}",
                    attempts=attempts,
                )
            except requests.RequestException as exc:
                return self._unverified(
                    status="transport_error",
                    error=f"Hero request failed: {exc}",
                    attempts=attempts,
                )

            status_code = getattr(response, "status_code", None)
            if not isinstance(status_code, int):
                return self._unverified(
                    status="invalid_response",
                    error="Hero response has no integer HTTP status",
                    attempts=attempts,
                )
            if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._backoff(attempt)
                continue
            if not 200 <= status_code < 300:
                raw = self._optional_json_object(response)
                return self._unverified(
                    status=f"http_{status_code}",
                    error=f"Hero returned HTTP {status_code}: {self._response_error_detail(response, raw)}",
                    http_status=status_code,
                    attempts=attempts,
                    raw=raw,
                )

            try:
                data = response.json()
            except (TypeError, ValueError) as exc:
                return self._unverified(
                    status="invalid_response",
                    error=f"Hero returned invalid JSON: {exc}",
                    http_status=status_code,
                    attempts=attempts,
                )
            if not isinstance(data, Mapping):
                return self._unverified(
                    status="invalid_response",
                    error="Hero JSON response must be an object",
                    http_status=status_code,
                    attempts=attempts,
                )
            return self._normalize_success(data, http_status=status_code, attempts=attempts)

        raise AssertionError("unreachable")

    def __call__(self, db_name: str, question: str, sql: str) -> VerificationResult:
        return self.verify(db_name=db_name, question=question, sql=sql)

    @staticmethod
    def _metadata_url(hero_url: str) -> str:
        parsed = urlsplit(hero_url)
        metadata_path = parsed.path.rstrip("/") + "/metadata"
        return urlunsplit(
            (parsed.scheme, parsed.netloc, metadata_path, parsed.query, "")
        )

    @classmethod
    def _normalize_metadata(
        cls,
        data: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        metadata_version = data.get("metadata_version")
        if metadata_version != 3 or isinstance(metadata_version, bool):
            return None, "metadata_version"
        if data.get("service") != "hero":
            return None, "service"
        method_name = cls._optional_non_empty_text(data.get("method_name"))
        if method_name is None:
            return None, "method_name"
        runtime_model_class = cls._optional_non_empty_text(
            data.get("runtime_model_class")
        )
        if runtime_model_class is None:
            return None, "runtime_model_class"
        service_source_sha256 = cls._normalize_sha256(
            data.get("service_source_sha256")
        )
        if service_source_sha256 is None:
            return None, "service_source_sha256"

        embedding_model = data.get("embedding_model")
        if not isinstance(embedding_model, Mapping):
            return None, "embedding_model"
        model_id_or_path = cls._optional_non_empty_text(embedding_model.get("id_or_path"))
        if model_id_or_path is None:
            return None, "embedding_model.id_or_path"
        resolved_model_path = embedding_model.get("resolved_path")
        if resolved_model_path is not None:
            resolved_model_path = cls._optional_non_empty_text(resolved_model_path)
            if resolved_model_path is None:
                return None, "embedding_model.resolved_path"
        revision = embedding_model.get("revision")
        if revision is not None:
            revision = cls._normalize_hex_digest(revision, length=40)
            if revision is None:
                return None, "embedding_model.revision"
        artifact_sha256 = embedding_model.get("sha256")
        if artifact_sha256 is not None:
            artifact_sha256 = cls._normalize_sha256(artifact_sha256)
            if artifact_sha256 is None:
                return None, "embedding_model.sha256"
        if revision is None and artifact_sha256 is None:
            return None, "embedding_model.identity"

        checkpoint = data.get("checkpoint")
        if not isinstance(checkpoint, Mapping):
            return None, "checkpoint"
        checkpoint_path = cls._optional_non_empty_text(checkpoint.get("path"))
        if checkpoint_path is None:
            return None, "checkpoint.path"
        checkpoint_sha256 = cls._normalize_sha256(checkpoint.get("sha256"))
        if checkpoint_sha256 is None:
            return None, "checkpoint.sha256"

        calcite = data.get("calcite")
        if not isinstance(calcite, Mapping):
            return None, "calcite"
        if calcite.get("status") != "available":
            return None, "calcite.status"
        calcite_metadata = calcite.get("metadata")
        normalized_calcite, calcite_error = cls._normalize_calcite_metadata(
            calcite_metadata
        )
        if normalized_calcite is None:
            return None, f"calcite.metadata.{calcite_error}"
        calcite_metadata_sha256 = cls._normalize_sha256(
            calcite.get("metadata_sha256")
        )
        if calcite_metadata_sha256 is None:
            return None, "calcite.metadata_sha256"
        canonical_calcite = json.dumps(
            normalized_calcite,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        if hashlib.sha256(canonical_calcite).hexdigest() != calcite_metadata_sha256:
            return None, "calcite.metadata_sha256"

        return (
            {
                "metadata_version": 3,
                "service": "hero",
                "method_name": method_name,
                "runtime_model_class": runtime_model_class,
                "service_source_sha256": service_source_sha256,
                "embedding_model": {
                    key: value
                    for key, value in {
                        "id_or_path": model_id_or_path,
                        "resolved_path": resolved_model_path,
                        "revision": revision,
                        "sha256": artifact_sha256,
                    }.items()
                    if value is not None
                },
                "checkpoint": {
                    "path": checkpoint_path,
                    "sha256": checkpoint_sha256,
                },
                "calcite": {
                    "status": "available",
                    "metadata": normalized_calcite,
                    "metadata_sha256": calcite_metadata_sha256,
                },
            },
            None,
        )

    @classmethod
    def _normalize_calcite_metadata(
        cls,
        data: Any,
    ) -> tuple[dict[str, Any] | None, str | None]:
        if not isinstance(data, Mapping):
            return None, "payload"
        metadata_version = data.get("metadata_version")
        if metadata_version != 1 or isinstance(metadata_version, bool):
            return None, "metadata_version"
        if data.get("service") != "sqlplan":
            return None, "service"
        runtime_class = cls._optional_non_empty_text(data.get("runtime_class"))
        if runtime_class != _SQLPLAN_RUNTIME_CLASS:
            return None, "runtime_class"
        artifact = data.get("artifact")
        if not isinstance(artifact, Mapping):
            return None, "artifact"
        if artifact.get("kind") != "jar":
            return None, "artifact.kind"
        artifact_sha256 = cls._normalize_sha256(artifact.get("sha256"))
        if artifact_sha256 is None:
            return None, "artifact.sha256"
        return (
            {
                "metadata_version": 1,
                "service": "sqlplan",
                "runtime_class": runtime_class,
                "artifact": {
                    "kind": "jar",
                    "sha256": artifact_sha256,
                },
            },
            None,
        )

    @staticmethod
    def _optional_non_empty_text(value: Any) -> str | None:
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _normalize_sha256(value: Any) -> str | None:
        return HeroVerifierClient._normalize_hex_digest(value, length=64)

    @staticmethod
    def _normalize_hex_digest(value: Any, *, length: int) -> str | None:
        if not isinstance(value, str) or len(value) != length:
            return None
        try:
            int(value, 16)
        except ValueError:
            return None
        return value.lower()

    @staticmethod
    def _required_text(value: str, field_name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
        return value.strip()

    def _normalize_success(
        self,
        data: Mapping[str, Any],
        *,
        http_status: int,
        attempts: int,
    ) -> VerificationResult:
        missing_fields = [name for name in ("verified", "score", "status") if name not in data]
        if missing_fields:
            return self._unverified(
                status="invalid_response",
                error=f"Hero response is missing required field(s): {', '.join(missing_fields)}",
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )

        verified = data.get("verified")
        raw_status = data.get("status")
        score = self._valid_score(data.get("score"))
        if not isinstance(verified, bool):
            return self._unverified(
                status="invalid_response",
                error="Hero field 'verified' must be a boolean",
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )
        if not isinstance(raw_status, str) or not raw_status.strip():
            return self._unverified(
                status="invalid_response",
                error="Hero field 'status' must be a non-empty string",
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )
        if score is None:
            return self._unverified(
                status="invalid_response",
                error="Hero field 'score' must be a finite number between zero and one",
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )
        if not verified:
            return self._unverified(
                status=raw_status,
                error="Hero did not verify this SQL candidate",
                score=score,
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )
        if raw_status != "verified":
            return self._unverified(
                status="invalid_response",
                error=f"Hero returned verified=true with inconsistent status: {raw_status}",
                score=score,
                http_status=http_status,
                attempts=attempts,
                raw=data,
            )

        logical_plan = data.get("logical_plan")
        node_scores = self._float_tuple(data.get("node_scores"))
        node_properties = self._string_tuple(data.get("node_properties"))
        return VerificationResult(
            verified=True,
            # Preserve the decision rule used to produce the historical table.
            is_correct=score > self.threshold,
            score=score,
            threshold=self.threshold,
            status=raw_status,
            http_status=http_status,
            attempts=attempts,
            logical_plan=logical_plan if isinstance(logical_plan, str) else None,
            node_scores=node_scores,
            node_properties=node_properties,
            raw=dict(data),
        )

    @staticmethod
    def _valid_score(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        score = float(value)
        return score if math.isfinite(score) and 0 <= score <= 1 else None

    @staticmethod
    def _float_tuple(value: Any) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)):
            return ()
        result: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, Real) or not math.isfinite(float(item)):
                return ()
            result.append(float(item))
        return tuple(result)

    @staticmethod
    def _string_tuple(value: Any) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
            return ()
        return tuple(value)

    def _unverified(
        self,
        *,
        status: str,
        error: str,
        score: float | None = None,
        http_status: int | None = None,
        attempts: int = 1,
        raw: Mapping[str, Any] | None = None,
    ) -> VerificationResult:
        return VerificationResult(
            verified=False,
            is_correct=False,
            score=score,
            threshold=self.threshold,
            status=status,
            error=error,
            http_status=http_status,
            attempts=attempts,
            raw=dict(raw or {}),
        )

    def _backoff(self, retry_index: int) -> None:
        self.sleep(self.backoff_seconds * (2**retry_index))

    @staticmethod
    def _optional_json_object(response: Any) -> Mapping[str, Any]:
        try:
            data = response.json()
        except (TypeError, ValueError):
            return {}
        return dict(data) if isinstance(data, Mapping) else {}

    @staticmethod
    def _response_error_detail(response: Any, body: Mapping[str, Any]) -> str:
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
        error = body.get("error")
        if isinstance(error, str):
            return error
        if isinstance(error, Mapping) and isinstance(error.get("message"), str):
            return error["message"]
        text = getattr(response, "text", "")
        if isinstance(text, str) and text.strip():
            return text.strip()[:500]
        return "no response detail"


HeroClient = HeroVerifierClient


__all__ = [
    "HeroClient",
    "HeroMetadataResult",
    "HeroVerifierClient",
    "VerificationResult",
]
