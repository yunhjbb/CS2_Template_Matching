#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$repo/.venv-data/bin/python"
tm="$repo/benchmark/sw_profile/template_matching"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$python" -B "$tm/run_tm_streaming.py" --help
fi
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_streaming_native.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    lib="$run_dir/streaming_native.so"
    c++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared "$tm/tm_streaming_cpu.cpp" -o "$lib"
    "$python" -B "$tm/verify_tm_edge_cases.py" --cpu-native-library "$lib"
    "$python" -u "$tm/run_tm_streaming.py" --output "$run_dir" --backend cpu_native --cpu-native-library "$lib" "$@"
) 2>&1 | tee "$run_dir/run.log"
