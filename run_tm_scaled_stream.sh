#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: [TM_SCALE_SEED=0 | TM_SCALE_FROM=PREPARED_DIR] %s\n' "$0"
    printf 'Generate and compare nested 65/260/650-neuron Poisson workloads, or subset an existing pool.\n'
    exit 0
fi
if [[ $# != 0 ]]; then
    printf '%s takes no positional arguments. Run with --help.\n' "$0" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_scaled_stream.XXXXXX")
printf 'Scaled experiment directory: %s\n' "$out"
(
    if [[ -n ${TM_SCALE_FROM:-} ]]; then
        "$repo/.venv-data/bin/python" -u "$tm/prepare_tm_scaled_stream.py" subset \
            --output "$out/prepared" --source "$TM_SCALE_FROM"
    else
        "$repo/.venv-data/bin/python" -u "$tm/prepare_tm_scaled_stream.py" generate \
            --output "$out/prepared" --seed "${TM_SCALE_SEED:-0}"
    fi
    "$repo/.venv/bin/python" -u "$tm/prepare_tm_scaled_stream.py" reference --output "$out/prepared"
    cases_text=$("$repo/.venv-data/bin/python" -c \
        'import json, sys; print(*(c["case"] for c in json.load(open(sys.argv[1]))), sep="\n")' \
        "$out/prepared/cases.json")
    mapfile -t cases <<< "$cases_text"
    "$repo/run_tm_streaming.sh" --prepared "$out/prepared" --cases "${cases[@]}" \
        --gpu-variants dense_graph sparse_graph --repeats 3
    "$repo/run_tm_streaming_native.sh" --prepared "$out/prepared" --cases "${cases[@]}" \
        --cpu-threads 1 2 --repeats 3
) 2>&1 | tee "$out/run.log"
