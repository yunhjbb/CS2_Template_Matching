#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 == --help || $1 == -h ]]; then
    printf 'Usage: %s PREPARED_CASE_DIR\nSet TM_PROFILE_TILED=1 to also profile both template-tiled layouts.\n' "${0##*/}"
    if [[ ${1:-} == --help || ${1:-} == -h ]]; then exit 0; fi
    exit 2
fi
prepared=$(cd -- "$1" && pwd)
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runner="$repo/benchmark/sw_profile/template_matching/run_tm_fusion.py"
ncu=/usr/local/cuda/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum
metrics+=,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__warps_eligible.avg.per_cycle_active
metrics+=,smsp__thread_inst_executed.sum,smsp__inst_executed.sum

export OPENBLAS_NUM_THREADS=1
mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_fusion_profile.XXXXXX")
printf 'Profile directory: %s\n' "$out"
variants=(dense_fused sparse_fused_scan)
if [[ ${TM_PROFILE_TILED:-0} == 1 ]]; then
    variants+=(sparse_fused_scan_tiled sparse_fused_scan_tiled_original_layout)
fi
for input in bin5_original bin5_keep25_seed0; do
    for variant in "${variants[@]}"; do
        kernel=fused_scores
        if [[ $variant == sparse_fused_scan_tiled ]]; then
            kernel=fused_scores_tiled
        elif [[ $variant == sparse_fused_scan_tiled_original_layout ]]; then
            kernel=fused_scores_tiled_original_layout
        fi
        dir="$out/${input}_${variant}"
        mkdir "$dir"
        (
            cd "$dir"
            "$ncu" --kernel-name "$kernel" --launch-skip 1 --launch-count 1 \
                --clock-control none --metrics "$metrics" --csv --page raw --log-file "$dir/metrics.csv" \
                "$repo/.venv/bin/python" -u "$runner" --prepared "$prepared" --cases "$input" \
                --variants "$variant" --warmups 1 --repeats 1
            if ! rg -q 'gpu__time_duration\.sum' "$dir/metrics.csv"; then
                cat "$dir/metrics.csv" >&2
                exit 1
            fi
        ) 2>&1 | tee "$dir/run.log"
    done
done
