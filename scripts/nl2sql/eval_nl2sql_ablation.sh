#!/usr/bin/env bash

# Run the four strategies concurrently, each with its own resumable artifacts.
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: $0 OUTPUT_ROOT [runner options...]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="$1"
shift
mkdir -p "${OUTPUT_ROOT}/logs"

strategies=(no_correction prompt_verifier hero_without_lp_feedback hero_with_lp_feedback)
pids=()
for strategy in "${strategies[@]}"; do
    NL2SQL_STRATEGY="${strategy}" \
        NL2SQL_OUTPUT_DIR="${OUTPUT_ROOT}/${strategy}" \
        PYTHONUNBUFFERED=1 \
        bash "${SCRIPT_DIR}/eval_nl2sql.sh" "$@" \
        > "${OUTPUT_ROOT}/logs/${strategy}.log" 2>&1 &
    pids+=("$!")
    printf 'Started %s\n' "${strategy}"
done

status=0
for index in "${!pids[@]}"; do
    if wait "${pids[index]}"; then
        printf 'Completed %s\n' "${strategies[index]}"
    else
        printf 'Failed %s; see its log\n' "${strategies[index]}" >&2
        status=1
    fi
done
exit "${status}"
