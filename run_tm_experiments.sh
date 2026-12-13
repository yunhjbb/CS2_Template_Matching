#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cpu_python="$repo/.venv-data/bin/python"
gpu_python="$repo/.venv/bin/python"
source_dir="$repo/benchmark/sw_profile/template_matching"
runner="$source_dir/run_baseline_experiments.py"
repeats=${TM_REPEATS:-5}

if [[ ! $repeats =~ ^[1-9][0-9]*$ ]]; then
    printf 'TM_REPEATS must be a positive integer.\n' >&2
    exit 2
fi

# Check the allocation before building the CPU extension or starting timings.
"$gpu_python" -c 'import cupy as cp; print("CUDA check:", cp.arange(10).sum().item())'

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_experiments.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
exec > >(tee "$run_dir/run.log") 2>&1
cd "$run_dir"

# Build on this node because the upstream extension uses -march=native.
mkdir cpu_build
cp "$source_dir/cpu/"{setup.py,correlate.pyx} cpu_build/
if ! (cd cpu_build && "$cpu_python" setup.py build_ext --inplace) >cpu_build.log 2>&1; then
    tail -n 30 cpu_build.log >&2
    exit 1
fi

"$gpu_python" -u "$runner" prepare
"$cpu_python" -u "$runner" cpu "$repeats"
"$gpu_python" -u "$runner" gpu "$repeats"
"$gpu_python" -u "$runner" summarize

nsys=/usr/local/cuda/bin/nsys
if [[ ${TM_PROFILE:-1} == 0 ]]; then
    printf '\nNsight Systems profiling disabled by TM_PROFILE=0.\n'
elif [[ -x "$nsys" ]]; then
    printf '\nProfiling the original input in a separate execution.\n'
    if "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --stats=true \
        -o "$run_dir/gpu_baseline" "$gpu_python" -u "$runner" profile >nsys.log 2>&1; then
        printf 'Nsight output: %s/nsys.log\n' "$run_dir"
    else
        printf 'Nsight profiling failed. Baseline measurements are saved. See %s/nsys.log\n' "$run_dir" >&2
        tail -n 15 nsys.log >&2
        exit 1
    fi
else
    printf '\nNsight Systems is unavailable at %s.\n' "$nsys" >&2
fi

printf '\nSummary: %s/summary.csv\nRaw measurements: %s/timings.csv\n' "$run_dir" "$run_dir"
