#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s PREPARED_CASE_DIR\n' "$0" >&2
    exit 2
fi
prepared=$(cd -- "$1" && pwd)
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runner="$repo/benchmark/sw_profile/template_matching/run_tm_template_cache.py"
export OPENBLAS_NUM_THREADS=1

mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_template_cache.XXXXXX")
printf 'Results directory: %s\n' "$out"
(
    cd "$out"
    "$repo/.venv-data/bin/python" -u "$runner" cpu --prepared "$prepared"
    "$repo/.venv/bin/python" -u "$runner" gpu --prepared "$prepared"
) 2>&1 | tee "$out/run.log"
