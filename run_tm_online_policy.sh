#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
python="$repo/.venv/bin/python"
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close OPENBLAS_NUM_THREADS=1
runner=run_tm_online_policy
if [[ ${1:-} == --packet ]]; then
    runner=run_tm_online_packet
    shift
fi
if [[ ${TM_ONLINE_CPU_ENV:-0} == 1 ]]; then
    python="$repo/.venv-data/bin/python"
fi

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
    printf 'Use --packet as the first argument to release every score in periodic packets.\n'
    exec "$python" -B "$tm/$runner.py" --help
fi

mkdir -p "$repo/runspace"
results=$(mktemp -d "$repo/runspace/tm_online_policy.XXXXXX")
printf 'Results directory: %s\n' "$results"
library="$results/streaming_native.so"
c++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared "$tm/tm_streaming_cpu.cpp" -o "$library"
"$python" -u "$tm/$runner.py" --output "$results" --cpu-library "$library" "$@" \
    2>&1 | tee "$results/run.log"
