# Prepare the benchmark inputs

The 5 ms benchmarks use `cases.json`, `bin5_original.npz`, and `bin5_keep25_seed0.npz`. If you have these files, point the benchmark commands at their directory.

To generate the files, download [Area2_Bump from DANDI](https://dandiarchive.org/dandiset/000127) and place `sub-Han` in `benchmark/generate_workload/spike_generator/dandi_data/000127/`. Use the supplied `gen.params` with `mode = BUMP`.

After completing [setup](../README.md#setup), run from the repository root.

```bash
repo="$PWD"
tm="$repo/benchmark/sw_profile/template_matching"
data="$repo/runspace/inputs"

.venv-data/bin/python -m pip install 'nlb-tools==0.0.3' 'pandas==1.3.4' \
    'pynwb==3.1.3' 'h5py==3.14.0' 'hdmf==4.3.1'
(cd benchmark/generate_workload/spike_generator &&
    "$repo/.venv-data/bin/python" spike_generator.py &&
    "$repo/.venv-data/bin/python" template_generator.py)

mkdir -p "$data"
(cd "$data" && OPENBLAS_NUM_THREADS=1 "$repo/.venv/bin/python" \
    "$tm/run_tm_followup.py" prepare --recording max --seeds 0 --bin-widths 5)
```
