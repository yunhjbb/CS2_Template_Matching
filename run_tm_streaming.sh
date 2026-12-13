#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'TM_STREAM_BACKEND=cpu selects the Cython CPU path. The default uses CUDA.\n'
    exec "$repo/.venv-data/bin/python" -B "$tm/run_tm_streaming.py" --help
fi
if [[ $# == 0 ]]; then
    printf 'Usage: [TM_STREAM_BACKEND=cpu] %s --prepared PATH [--paced] [--repeats N]\n' "$0" >&2
    exit 2
fi

backend=${TM_STREAM_BACKEND:-cuda}
case "$backend" in
    cuda)
        python="$repo/.venv/bin/python"
        "$python" -c 'import cupy as cp; assert cp.cuda.runtime.getDeviceCount() > 0, "No allocated CUDA GPU"'
        ;;
    cpu)
        python="$repo/.venv-data/bin/python"
        export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1
        ;;
    *) printf 'TM_STREAM_BACKEND must be cuda or cpu.\n' >&2; exit 2 ;;
esac

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_streaming.XXXXXX")
printf 'Results directory: %s\n' "$run_dir"
(
    if [[ $backend == cpu ]]; then
        mkdir "$run_dir/cpu_build"
        cp "$tm/cpu/"{setup.py,correlate.pyx} "$run_dir/cpu_build/"
        if ! (cd "$run_dir/cpu_build" && "$python" setup.py build_ext --inplace) >"$run_dir/cpu_build.log" 2>&1; then
            tail -n 25 "$run_dir/cpu_build.log" >&2
            exit 1
        fi
    fi
    "$python" -u "$tm/run_tm_streaming.py" --output "$run_dir" --backend "$backend" "$@"
) 2>&1 | tee "$run_dir/run.log"
