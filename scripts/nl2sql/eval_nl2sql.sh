#!/usr/bin/env bash

set -euo pipefail

# Remote LLM settings are read by src.nl2sql. OPENAI_API_KEY may be omitted
# for a local OpenAI-compatible endpoint that does not require authentication.

PYTHON_BIN="${PYTHON_BIN:-python}"
STRATEGY="${NL2SQL_STRATEGY:-hero_with_lp_feedback}"
DATA_PATH="${BIRD_DATA_PATH:-data/bird/dev/dev.json}"
DATABASE_ROOT="${BIRD_DATABASE_ROOT:-data/bird/dev/dev_databases}"
OUTPUT_DIR="${NL2SQL_OUTPUT_DIR:-results/nl2sql/${STRATEGY}}"

exec "${PYTHON_BIN}" -m src.nl2sql.supervised \
    --strategy "${STRATEGY}" \
    --data-path "${DATA_PATH}" \
    --database-root "${DATABASE_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --resume \
    "$@"
