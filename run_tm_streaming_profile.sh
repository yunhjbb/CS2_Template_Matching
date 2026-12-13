#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s PREPARED_CASE_DIR\n' "$0" >&2
    exit 2
fi
prepared=$(cd -- "$1" && pwd)
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$repo/.venv/bin/python"
runner="$repo/benchmark/sw_profile/template_matching/run_tm_streaming.py"
nsys=/usr/local/cuda/bin/nsys
variant=${TM_PROFILE_VARIANT:-sparse_fused}

mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_stream_profile.XXXXXX")
printf 'Profile directory: %s\n' "$out"
for mode in unpaced paced; do
    dir="$out/$mode"
    mkdir "$dir"
    extra=()
    if [[ $mode == paced ]]; then extra=(--paced); fi
    "$nsys" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$dir/trace" "$python" -u "$runner" \
        --output "$dir" --prepared "$prepared" --cases bin5_original --gpu-variants "$variant" \
        --repeats 1 --profile-replay "${extra[@]}" 2>&1 | tee "$dir/run.log"
    "$nsys" stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
        "$dir/trace.nsys-rep" | tee "$dir/cuda_stats.txt"
done
