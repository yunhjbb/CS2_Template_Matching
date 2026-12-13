#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 1 && ( $1 == -h || $1 == --help ) ]]; then
    printf 'Usage: %s PREPARED_DIRECTORY\n' "${0##*/}"
    exit 0
fi
if [[ $# != 1 || ! -d $1 ]]; then
    printf 'Usage: %s PREPARED_DIRECTORY\n' "${0##*/}" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tm="$repo/benchmark/sw_profile/template_matching"
prepared=$(cd -- "$1" && pwd)
for file in cases.json bin5_original.npz bin5_keep25_seed0.npz; do
    if [[ ! -f $prepared/$file ]]; then
        printf 'Missing benchmark input: %s\n' "$prepared/$file" >&2
        exit 2
    fi
done

export OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
mkdir -p "$repo/runspace"
out=$(mktemp -d "$repo/runspace/tm_offline_comparison.XXXXXX")
printf 'Results directory: %s\n' "$out"
"$repo/.venv/bin/python" "$tm/run_tm_offline_upstream.py" \
    --prepared "$prepared" --output "$out" --cpu-python "$repo/.venv-data/bin/python"
"$repo/.venv/bin/python" "$tm/run_tm_offline_ablation.py" \
    --prepared "$prepared" --output "$out" --include-zero --cases bin5_original bin5_keep25_seed0
(cd "$out" && "$repo/.venv-data/bin/python" "$tm/run_tm_template_cache.py" cpu \
    --prepared "$prepared" --repeats 12 --bin-widths 5)
