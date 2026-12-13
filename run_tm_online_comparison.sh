#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
python="$repo/.venv/bin/python"
export OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close OPENBLAS_NUM_THREADS=1

if [[ $# == 0 || $1 == -h || $1 == --help ]]; then
    printf 'Usage: %s --prepared PATH [--cpu-threads N ...] [--repeats N]\n' "${0##*/}"
    printf 'Use --compare-selected --gpu-variants VARIANT ... for a subset.\n'
    exit 0
fi

mkdir -p "$repo/runspace"
results=$(mktemp -d "$repo/runspace/tm_online_comparison.XXXXXX")
printf 'Results directory: %s\n' "$results"
library="$results/streaming_native.so"
c++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared "$tm/tm_streaming_cpu.cpp" "$tm/tm_online_mailbox.cpp" -o "$library"
"$python" -u "$tm/run_tm_streaming.py" --output "$results" --backend online_compare \
    --cpu-native-library "$library" --paced --cases bin5_original --spin-us 200 --repeats 10 "$@" \
    2>&1 | tee "$results/run.log"
