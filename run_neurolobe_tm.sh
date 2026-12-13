#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
environment="$repo/.venv-data"
generator="$repo/benchmark/generate_workload/template_matching"
spike_data="$repo/benchmark/generate_workload/spike_generator/spiking_data"

cell_count=65
bin_ms=5
input_ms=10000
timesteps=$((input_ms / bin_ms))
if (( $# != 0 )); then
    if [[ $# != 2 || $1 != --timesteps || ! $2 =~ ^[1-9][0-9]{0,3}$ ]] || (( $2 > timesteps )); then
        printf 'Usage: %s [--timesteps 1-%s]\n' "$0" "$timesteps" >&2
        exit 2
    fi
    timesteps=$2
fi

if [[ ! -x "$environment/bin/python" ]]; then
    printf 'Python environment missing: %s\n' "$environment" >&2
    exit 1
fi
for input in spikes_BUMP_max.npz templates_BUMP.npz; do
    if [[ ! -r "$spike_data/$input" ]]; then
        printf 'Input data missing: %s\n' "$spike_data/$input" >&2
        exit 1
    fi
done

# The upstream wrappers launch their build steps with `python` from PATH.
export PATH="$environment/bin:$PATH"
python -c 'import Cython, setuptools, numpy, pandas, scipy, neo, quantities, elephant'

mkdir -p "$repo/runspace"
run_dir=$(mktemp -d "$repo/runspace/tm_65_5ms.XXXXXX")
printf 'Run directory: %s\n' "$run_dir"
exec > >(tee "$run_dir/run.log") 2>&1

# The upstream wrappers generate files relative to their working directory.
cp -R "$repo/simulator" "$repo/utils" "$run_dir/"
mkdir -p "$run_dir/benchmark/dataset" "$run_dir/input"

workload="TM_${cell_count}_BUMP_max_${bin_ms}"

python - "$repo" "$generator" "$spike_data" "$run_dir" "$workload" "$cell_count" "$bin_ms" "$input_ms" "$timesteps" <<'PY'
import configparser
from pathlib import Path
import sys

repo, generator, spike_data, run = map(Path, sys.argv[1:5])
workload, cells = sys.argv[5:7]
bin_ms, input_ms, timesteps = map(int, sys.argv[7:])

config = configparser.ConfigParser()
config.read(generator / 'tm.params')
config['general']['spike_data'] = str(spike_data / 'spikes_BUMP_max.npz')
config['general']['template_data'] = str(spike_data / 'templates_BUMP.npz')
config['general']['result_dir'] = str(run / 'benchmark' / 'dataset') + '/'
config['general']['duration'] = str(input_ms)
config['template_matching']['target_cell_num'] = cells
config['template_matching']['bin_width'] = str(bin_ms)
with (run / 'input' / 'tm.params').open('w') as output:
    config.write(output)

config = configparser.ConfigParser()
config.read(repo / 'example_tm.cfg')
task = config['task_params']
task['workload_name'] = workload
task['workload_timestep'] = str(timesteps)
task['dt'] = str(bin_ms * 1_000_000)
with (run / 'tm.cfg').open('w') as output:
    config.write(output)
PY

printf '\nGenerating NeuroLobe simulator input\n'
(cd "$run_dir/input" && python -u "$generator/TemplateMatching.py")

cd "$run_dir"
printf '\nCompiling NeuroLobe simulator workload\n'
python -u "$repo/compile.py" "$repo/simulator.cfg" tm.cfg
for artifact in sim_params task_params ext_params arch_state; do
    if [[ ! -s "simulator_executables/$artifact.pkl" ]]; then
        printf 'Simulator compilation did not produce %s.pkl\n' "$artifact" >&2
        exit 1
    fi
done

printf '\nRunning the NeuroLobe hardware simulation\n'
python -u "$repo/simulate.py" | tee simulation.log
profile=runspace/test/simulator/profile_result.pkl
if [[ ! -s "$profile" ]] || ! grep -q '^Energy consumption:' simulation.log; then
    printf 'Simulation did not produce performance results. See %s/run.log\n' "$run_dir" >&2
    exit 1
fi

printf '\nSimulated timestep latency (ns):\n'
awk -v timesteps="$timesteps" '/^task: 0 \|/ && $4 >= 0 && $4 < timesteps { for (i = 1; i < NF; i++) if ($i == "latency") {
    ns = $(i + 1); total += ns; count++;
    if (count == 1 || ns < min) min = ns;
    if (ns > max) max = ns;
    break;
} } END {
    if (count != timesteps) {
        printf "  Expected %d timestep records, found %d\n", timesteps, count;
        exit 1;
    }
    printf "  %d timesteps, mean %.1f, min %d, max %d\n", count, total / count, min, max;
}' simulation.log
grep '^Energy consumption:' simulation.log
printf 'Log: %s/run.log\nProfile: %s/%s\n' "$run_dir" "$run_dir" "$profile"
