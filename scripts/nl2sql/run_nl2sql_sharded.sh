#!/usr/bin/env bash
# Run one NL2SQL strategy on BIRD dev in parallel shards, then merge the shards.
#
# Shard k evaluates the source indices k, k+SHARDS, k+2*SHARDS, ... in its own
# resumable run directory OUTPUT_DIR/shard_<kk>; afterwards the shards are merged
# into OUTPUT_DIR (predictions.jsonl, manifest.json, summary.json/md).
#
#   STRATEGY=no_correction OUTPUT_DIR=results/nl2sql_rerun/x/no_correction \
#       bash scripts/nl2sql/run_nl2sql_sharded.sh --no-enable-thinking --max-tokens 4096 --seed 0
#
# Environment: STRATEGY, OUTPUT_DIR (required); SHARDS (default 8), NUM_EXAMPLES
# (default 1534), PYTHON_BIN. OPENAI_MODEL_NAME / OPENAI_API_BASE_URL / OPENAI_API_KEY
# and HERO_URL are read by src.nl2sql. All remaining arguments go to src.nl2sql.supervised.
set -euo pipefail

: "${STRATEGY:?set STRATEGY}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SHARDS="${SHARDS:-8}"
NUM_EXAMPLES="${NUM_EXAMPLES:-1534}"
DATA_PATH="${BIRD_DATA_PATH:-data/bird/dev/dev.json}"
DATABASE_ROOT="${BIRD_DATABASE_ROOT:-data/bird/dev/dev_databases}"
GOLD_SQL_PATH="${BIRD_GOLD_SQL_PATH:-data/bird/dev/dev_gold.sql}"

export PYTHONPATH="${PYTHONPATH:-.}" PYTHONUNBUFFERED=1
mkdir -p "${OUTPUT_DIR}"

pids=()
for ((shard = 0; shard < SHARDS; shard++)); do
    shard_dir="$(printf '%s/shard_%02d' "${OUTPUT_DIR}" "${shard}")"
    mapfile -t indices < <(seq "${shard}" "${SHARDS}" "$((NUM_EXAMPLES - 1))")
    "${PYTHON_BIN}" -m src.nl2sql.supervised \
        --strategy "${STRATEGY}" \
        --data-path "${DATA_PATH}" \
        --database-root "${DATABASE_ROOT}" \
        --gold-sql-path "${GOLD_SQL_PATH}" \
        --comparator legacy_set \
        --indices "${indices[@]}" \
        --output-dir "${shard_dir}" \
        "$@" > "${shard_dir}.log" 2>&1 &
    pids+=("$!")
done

status=0
for index in "${!pids[@]}"; do
    wait "${pids[index]}" || { echo "shard ${index} failed; see ${OUTPUT_DIR}/shard_$(printf '%02d' "${index}").log" >&2; status=1; }
done
(( status == 0 )) || exit "${status}"

"${PYTHON_BIN}" scripts/nl2sql/merge_nl2sql_shards.py --output-dir "${OUTPUT_DIR}" --expected "${NUM_EXAMPLES}" \
    "${OUTPUT_DIR}"/shard_[0-9][0-9]
