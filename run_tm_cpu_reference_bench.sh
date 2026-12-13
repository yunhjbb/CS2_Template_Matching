#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$repo/.venv-data/bin/python"
runner="$repo/benchmark/sw_profile/template_matching/run_tm_cpu_reference_bench.py"
export OPENBLAS_NUM_THREADS=1

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_cpu_batch.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    cd "$run_dir"
    "$python" -u "$runner" "$@"
) 2>&1 | tee "$run_dir/run.log"
