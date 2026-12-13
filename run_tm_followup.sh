#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cpu_python="$repo/.venv-data/bin/python"
gpu_python="$repo/.venv/bin/python"
tm="$repo/benchmark/sw_profile/template_matching"
runner="$tm/run_tm_followup.py"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$gpu_python" "$runner" prepare --help
fi
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
"$gpu_python" -c 'import cupy as cp; assert cp.cuda.runtime.getDeviceCount() > 0, "No allocated CUDA GPU"'

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_followup.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    cd "$run_dir"
    mkdir cpu_build
    cp "$tm/cpu/"{setup.py,correlate.pyx} cpu_build/
    if ! (cd cpu_build && "$cpu_python" setup.py build_ext --inplace) >cpu_build.log 2>&1; then
        tail -n 25 cpu_build.log >&2
        exit 1
    fi

    "$gpu_python" -u "$runner" prepare "$@"
    "$cpu_python" -u "$runner" cpu "$@"
    "$gpu_python" -u "$runner" gpu "$@"
    "$gpu_python" -u "$runner" summarize "$@"
    printf '\nCPU vs. GPU: %s/comparison.csv\nLaunch and thread sweep: %s/variant_summary.csv\n' \
        "$run_dir" "$run_dir"
) 2>&1 | tee "$run_dir/run.log"
