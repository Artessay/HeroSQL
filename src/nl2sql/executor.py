"""Constrained SQLite execution for NL2SQL evaluation."""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


class QueryValidationError(ValueError):
    """Raised internally when generated SQL is outside the allowed subset."""


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Serializable outcome of one SQLite query."""

    sql: str
    rows: tuple[tuple[Any, ...], ...] | None
    error: str | None
    error_type: str | None
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def success(self) -> bool:
        return self.ok

    @property
    def row_count(self) -> int | None:
        return len(self.rows) if self.rows is not None else None

    def to_dict(self, *, include_rows: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ok": self.ok,
            "error": self.error,
            "error_type": self.error_type,
            "duration_ms": self.duration_ms,
            "row_count": self.row_count,
        }
        if include_rows:
            result["rows"] = self.rows
        return result


class ReadOnlySQLiteExecutor:
    """Execute a single SELECT/CTE under SQLite read-only defenses.

    The database is opened with ``mode=ro`` and ``PRAGMA query_only=ON``.  An
    authorizer additionally rejects every operation other than reading,
    selecting and invoking built-in SQL functions.  A progress handler bounds
    long-running SQLite bytecode without introducing third-party dependencies.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 120.0,
        progress_steps: int = 1_000,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if progress_steps <= 0:
            raise ValueError("progress_steps must be positive")
        self.timeout_seconds = float(timeout_seconds)
        self.progress_steps = progress_steps

    def execute(self, database_path: str | Path, sql: str) -> ExecutionResult:
        started = time.monotonic()
        try:
            statement = _validate_single_read_query(sql)
        except (QueryValidationError, TypeError) as error:
            return self._failure(sql, error, started)

        try:
            resolved_path = Path(database_path).expanduser().resolve(strict=True)
            if not resolved_path.is_file():
                raise FileNotFoundError(f"SQLite database is not a file: {resolved_path}")
        except (OSError, TypeError) as error:
            return self._failure(sql, error, started)

        connection: sqlite3.Connection | None = None
        deadline = time.monotonic() + self.timeout_seconds
        try:
            uri = f"{resolved_path.as_uri()}?mode=ro"
            connection = sqlite3.connect(
                uri,
                uri=True,
                timeout=self.timeout_seconds,
                check_same_thread=False,
            )
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_read_only_authorizer)
            connection.set_progress_handler(
                lambda: 1 if time.monotonic() >= deadline else 0,
                self.progress_steps,
            )
            cursor = connection.execute(statement)
            rows = tuple(tuple(row) for row in cursor.fetchall())
            return ExecutionResult(
                sql=sql,
                rows=rows,
                error=None,
                error_type=None,
                duration_ms=_elapsed_ms(started),
            )
        except Exception as error:  # SQLite exposes several DatabaseError subclasses.
            if isinstance(error, sqlite3.OperationalError) and str(error).lower() == "interrupted":
                error = TimeoutError(f"SQLite query exceeded {self.timeout_seconds:g} seconds")
            return self._failure(sql, error, started)
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _failure(sql: Any, error: Exception, started: float) -> ExecutionResult:
        return ExecutionResult(
            sql=sql if isinstance(sql, str) else repr(sql),
            rows=None,
            error=str(error),
            error_type=type(error).__name__,
            duration_ms=_elapsed_ms(started),
        )


def _read_only_authorizer(
    action_code: int,
    _arg1: str | None,
    _arg2: str | None,
    _database_name: str | None,
    _trigger_name: str | None,
) -> int:
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    recursive = getattr(sqlite3, "SQLITE_RECURSIVE", None)
    if recursive is not None:
        allowed_actions.add(recursive)
    return sqlite3.SQLITE_OK if action_code in allowed_actions else sqlite3.SQLITE_DENY


def _validate_single_read_query(sql: str) -> str:
    if not isinstance(sql, str):
        raise TypeError("SQL must be a string")
    statements = _split_sql_statements(sql)
    if len(statements) != 1:
        raise QueryValidationError("exactly one SQL statement is required")

    statement = statements[0]
    first_token = re.match(r"[A-Za-z]+", statement.lstrip())
    if first_token is None or first_token.group(0).upper() not in {"SELECT", "WITH"}:
        raise QueryValidationError("only SELECT queries (optionally beginning with WITH) are allowed")
    return statement


def _split_sql_statements(sql: str) -> Sequence[str]:
    """Split on unquoted semicolons and erase SQL comments.

    This is intentionally a small lexical guard, not a SQL parser.  SQLite's
    single-statement execution and authorizer are the authoritative backstops.
    """

    statements: list[str] = []
    buffer: list[str] = []
    state = "normal"
    index = 0
    while index < len(sql):
        char = sql[index]
        following = sql[index + 1] if index + 1 < len(sql) else ""

        if state == "normal":
            if char == "-" and following == "-":
                buffer.extend((" ", " "))
                state = "line_comment"
                index += 2
                continue
            if char == "/" and following == "*":
                buffer.extend((" ", " "))
                state = "block_comment"
                index += 2
                continue
            if char in {"'", '"', "`"}:
                state = {"'": "single_quote", '"': "double_quote", "`": "backtick"}[char]
                buffer.append(char)
                index += 1
                continue
            if char == "[":
                state = "bracket"
                buffer.append(char)
                index += 1
                continue
            if char == ";":
                statement = "".join(buffer).strip()
                if statement:
                    statements.append(statement)
                buffer = []
                index += 1
                continue
            buffer.append(char)
            index += 1
            continue

        if state == "line_comment":
            if char in {"\n", "\r"}:
                buffer.append(char)
                state = "normal"
            else:
                buffer.append(" ")
            index += 1
            continue

        if state == "block_comment":
            if char == "*" and following == "/":
                buffer.extend((" ", " "))
                state = "normal"
                index += 2
            else:
                buffer.append("\n" if char == "\n" else " ")
                index += 1
            continue

        closing_character = {
            "single_quote": "'",
            "double_quote": '"',
            "backtick": "`",
            "bracket": "]",
        }[state]
        buffer.append(char)
        if char == closing_character:
            if following == closing_character:
                buffer.append(following)
                index += 2
                continue
            state = "normal"
        index += 1

    statement = "".join(buffer).strip()
    if statement:
        statements.append(statement)
    return statements


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1_000, 3)
