#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python="$repo/.venv/bin/python"
tm="$repo/benchmark/sw_profile/template_matching"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Set TM_PREPARED_DIR to reuse prepared cases.\n'
    exec "$python" -B "$tm/run_tm_fusion.py" --help
fi
export OPENBLAS_NUM_THREADS=1
"$python" -c 'import cupy as cp; assert cp.cuda.runtime.getDeviceCount() > 0, "No allocated CUDA GPU"'
prepared=${TM_PREPARED_DIR:-}
if [[ -n $prepared ]]; then
    prepared=$(cd -- "$prepared" && pwd)
fi

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_fusion.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    cd "$run_dir"
    if [[ -z $prepared ]]; then
        "$python" -u "$tm/run_tm_followup.py" prepare
    fi
    "$python" -u "$tm/run_tm_fusion.py" --prepared "${prepared:-$run_dir}" "$@"
) 2>&1 | tee "$run_dir/run.log"
