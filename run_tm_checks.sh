#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
python_cpu="$repo/.venv-data/bin/python"
python_gpu="$repo/.venv/bin/python"
check="$tm/verify_tm_edge_cases.py"
sanitizer=/usr/local/cuda/bin/compute-sanitizer
project_kernels='regex=(fused_frame|ingest_frame|update_partials|finish_frame|advance_tick|template_stats|scatter_events|fused_scores|dense_scores|sparse_scores)'
export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE

gpu=1
case "${1:-}" in
    "") ;;
    --cpu-only) gpu=0 ;;
    -h|--help)
        printf 'Usage: %s [--cpu-only]\nSet TM_SANITIZERS=1 to add CUDA Compute Sanitizer checks in GPU runs.\n' "${0##*/}"
        exit 0
        ;;
    *)
        printf 'Unknown option: %s\n' "$1" >&2
        exit 2
        ;;
esac
if (( gpu )); then
    "$python_gpu" -c 'from cupy.cuda.runtime import getDeviceCount; raise SystemExit(0 if getDeviceCount() else "No allocated CUDA GPU")'
fi
mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_checks.XXXXXX")
printf 'Check directory: %s\n' "$out"
fixtures=(--random-cases "${TM_CHECK_CASES:-63}" --seed "${TM_CHECK_SEED:-67}")

mkdir "$out/cpu_build"
cp "$tm/cpu/"{setup.py,correlate.pyx} "$out/cpu_build/"
if ! (cd "$out/cpu_build" && "$python_cpu" setup.py build_ext --inplace) >"$out/cython_build.log" 2>&1; then
    tail -n 25 "$out/cython_build.log" >&2
    exit 1
fi
native="$out/streaming_native.so"
c++ -O3 -march=native -std=c++17 -fopenmp -fPIC -shared "$tm/tm_streaming_cpu.cpp" -o "$native"

if (( gpu )); then
    "$python_gpu" -B "$check" "${fixtures[@]}" 2>&1 | tee "$out/gpu.log"
fi
"$python_cpu" -B "$check" "${fixtures[@]}" --cpu-build "$out/cpu_build" 2>&1 | tee "$out/cython.log"
"$python_cpu" -B "$check" "${fixtures[@]}" --cpu-native-library "$native" 2>&1 | tee "$out/cpu_native.log"
"$python_cpu" -B "$check" "${fixtures[@]}" --cpu-offline 2>&1 | tee "$out/cpu_offline.log"

if (( gpu )) && [[ ${TM_SANITIZERS:-0} == 1 ]]; then
    for tool in memcheck racecheck initcheck; do
        scope=()
        # Initcheck needs to observe the writes made by the CuPy preparation kernels.
        if [[ $tool == racecheck ]]; then scope=(--kernel-name "$project_kernels"); fi
        "$sanitizer" --tool "$tool" --error-exitcode 85 "${scope[@]}" \
            --log-file "$out/$tool.log" "$python_gpu" -B "$check" \
            --random-cases "${TM_SANITIZER_CASES:-3}" --seed "${TM_CHECK_SEED:-67}" 2>&1 | tee "$out/$tool.app.log"
        tail -n 4 "$out/$tool.log"
    done
fi

printf 'Validation complete. Logs: %s\n' "$out"
