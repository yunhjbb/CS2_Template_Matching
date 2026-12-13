#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$repo/.venv/bin/python"
runner="$repo/benchmark/sw_profile/template_matching/run_cuda_sweep.py"

if [[ ! -x "$python" ]]; then
    printf 'Missing GPU Python environment: %s\n' "$python" >&2
    exit 1
fi

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$python" "$runner" --help
fi

export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_cuda_sweep.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    cd "$run_dir"
    "$python" -u "$runner" "$@"
) 2>&1 | tee "$run_dir/run.log"
