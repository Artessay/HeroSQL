#!/usr/bin/env python3
"""
Convert Ambrosia CSV to BIRD-SQL compatible JSON format.

Usage:
  python convert_ambrosia_to_bird.py --input ambrosia.csv --output ambrosia_bird_sql.json

Input CSV expected columns (typical in ambrosia.csv):
  - question
  - gold_queries
  - ambig_question
  - ambig_queries
  - db_dump
  - db_file
  - is_ambiguous
  - (other columns are ignored for output but may be used for control)

Output JSON: a list of objects with keys matching HuggingFace bird-sql dataset:
  - db_id: string (derived from db_file basename without extension)
  - question: string (prefer ambig_question when is_ambiguous is True and ambig_question not empty)
  - SQL: string (uppercase key); choose gold_queries if available; when ambiguous, expand ambig_queries list
  - schema: string (the raw DDL from db_dump)
  - evidence: string (empty by default)

Robustness:
  - Preserve original newlines and indentation in SQL and schema fields.
  - If ambig_queries is a Python-literal string list, parse via ast.literal_eval; otherwise, fallback regex splitting.
  - When no SQL (neither gold_queries nor ambig_queries usable), skip the row.
  - When question empty, try ambig_question; if still empty, skip the row.
  - Print summary statistics to stdout.

Author: Aime
"""

import csv
import json
import os
import sys
import ast
import re
from typing import List, Optional, Dict, Any


def parse_bool(val: Any) -> bool:
    """Parse boolean-ish values from CSV into Python bool.
    Accepts: True/False, true/false, 1/0, yes/no.
    """
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"true", "t", "1", "yes", "y"}:
        return True
    if s in {"false", "f", "0", "no", "n"}:
        return False
    # default to False if unclear
    return False


def derive_db_id(db_file: Optional[str]) -> str:
    """Derive db_id from db_file path by stripping directory and extension.
    If db_file is missing, return 'unknown_db'.
    """
    if not db_file:
        return "unknown_db"
    base = os.path.basename(db_file)
    name, _ext = os.path.splitext(base)
    # Handle cases like ".sqlite" or other extensions; name already stripped.
    return name or "unknown_db"


def normalize_text(s: Optional[str]) -> str:
    """Return string or empty string if None; keep original newlines/indentation."""
    if s is None:
        return ""
    return str(s)


_SQL_START_RE = re.compile(r"(?i)\b(SELECT|WITH)\b")
_SPLIT_SEMI_RE = re.compile(r";\s*(?=(?:SELECT|WITH)\b)", re.IGNORECASE)


def _split_queries_fallback(s: str) -> List[str]:
    """Best-effort split of multiple SQL statements from a raw string when literal_eval fails.
    Heuristics:
      - Split on semicolons that are followed by SELECT/WITH.
      - If no semicolons, split at each position where a new SELECT/WITH appears.
    Preserve original formatting for each chunk.
    """
    raw = s.strip()
    if not raw:
        return []
    # Unescape common CRLF artifacts for better splitting, but keep content as-is for each chunk
    # We won't alter chunk internals; only splitting benefits from unified form
    unified = raw
    # First try semicolon-based splitting when there's evidence of multiple queries
    if _SPLIT_SEMI_RE.search(unified):
        parts = _SPLIT_SEMI_RE.split(unified)
        chunks = [p.strip() for p in parts if p.strip()]
        return chunks
    # Otherwise, split at SELECT/WITH boundaries while keeping the keyword
    # We use a regex that creates zero-width splits at positions preceding SELECT/WITH
    boundaries = [m.start() for m in _SQL_START_RE.finditer(unified)]
    if not boundaries:
        # If we see closing quotes around apparent queries, try to split by ',' patterns
        # This is a last-resort heuristic
        comma_split = re.split(r"\'\s*,\s*\'|\"\s*,\s*\"", unified)
        if len(comma_split) > 1:
            return [c.strip().strip("'\"") for c in comma_split if c.strip()]
        # As a final fallback, return the entire string if it contains SELECT/WITH somewhere
        if _SQL_START_RE.search(unified):
            return [unified]
        return []
    # Build chunks by slicing at boundaries
    chunks: List[str] = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(unified)
        chunk = unified[start:end].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def parse_ambig_queries(val: Optional[str]) -> Optional[List[str]]:
    """Parse ambig_queries column into a list of SQL strings.
    Preferred: ast.literal_eval when the input is a Python list literal like ["SELECT ...", "SELECT ..."].
    Fallback: best-effort splitting using regex heuristics.
    Returns None when no usable queries are found.
    """
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # Try literal_eval first
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            # Ensure items are strings
            items = [normalize_text(x).strip() for x in parsed if normalize_text(x).strip()]
            if items:
                return items
            return None
        # If it's a single string, accept as one query
        if isinstance(parsed, str):
            st = parsed.strip()
            return [st] if st else None
    except Exception:
        # Fallback below
        pass
    # Heuristic splitting fallback
    chunks = _split_queries_fallback(s)
    if chunks:
        return chunks
    return None


def build_record(db_id: str, question: str, sql: str) -> Dict[str, Any]:
    """Build the output object according to BIRD-SQL keys."""
    return {
        "db_id": db_id,
        "question": question,
        "SQL": sql,
    }


def convert(input_path: str, output_path: str) -> Dict[str, int]:
    """Perform conversion and write JSON array to output_path.
    Returns statistics dict.
    """
    total_rows = 0
    output_records = 0
    skipped_no_sql = 0
    skipped_no_question = 0
    ambig_parse_fail = 0

    results: List[Dict[str, Any]] = []

    with open(input_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        # Verify header minimal
        fieldnames = reader.fieldnames or []
        required_cols = {"question", "gold_queries", "ambig_question", "ambig_queries", "db_dump", "db_file", "is_ambiguous"}
        missing = required_cols - set(fieldnames)
        if missing:
            print(f"[WARN] Input CSV missing expected columns: {sorted(missing)}", file=sys.stderr)
        for row in reader:
            total_rows += 1
            question = normalize_text(row.get("question")).strip()
            ambig_question = normalize_text(row.get("ambig_question")).strip()
            is_amb = parse_bool(row.get("is_ambiguous"))
            # choose question text
            chosen_q = ambig_question if (is_amb and ambig_question) else question
            if not chosen_q:
                skipped_no_question += 1
                continue
            sql_gold = normalize_text(row.get("gold_queries")).strip()
            ambig_raw = row.get("ambig_queries")
            schema = normalize_text(row.get("db_dump"))
            db_id = derive_db_id(normalize_text(row.get("db_file")))

            if is_amb:
                queries = parse_ambig_queries(ambig_raw)
                if queries is None or len(queries) == 0:
                    # fallback to gold
                    if sql_gold:
                        results.append(build_record(db_id, chosen_q, sql_gold))
                        output_records += 1
                    else:
                        skipped_no_sql += 1
                        # Record a parse fail for ambiguous case specifically
                        ambig_parse_fail += 1
                    continue
                # expand one record per SQL
                for q in queries:
                    if q:
                        results.append(build_record(db_id, chosen_q, q))
                        output_records += 1
                continue
            else:
                # Non-ambiguous: prefer gold; ignore ambig_queries even if present
                if sql_gold:
                    results.append(build_record(db_id, chosen_q, sql_gold))
                    output_records += 1
                else:
                    skipped_no_sql += 1
                continue

    # Write JSON array
    # Ensure UTF-8 and compact separators; preserve content as-is
    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(results, out, ensure_ascii=False, indent=4)

    print("Conversion summary:")
    print(f"  Input rows: {total_rows}")
    print(f"  Output records: {output_records}")
    print(f"  Skipped (no question): {skipped_no_question}")
    print(f"  Skipped (no SQL): {skipped_no_sql}")
    print(f"  Ambig queries parse failures: {ambig_parse_fail}")


if __name__ == "__main__":
    convert("data/ambrosia/ambrosia.csv", "data/ambrosia/dev/dev.json")