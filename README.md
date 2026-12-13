# Accelerating Sparse Neural Template Matching on a GPU

This project extends [NeuroLobe](https://github.com/SNU-HPCS/NeuroLobe) with CUDA kernels that use sparse spike events to compute squared Pearson scores. It compares offline batch scoring and online scoring at 5 ms intervals against CPU and GPU baselines.

## Setup

Use Linux with a C++17 compiler, OpenMP, and CUDA 13 for GPU runs. Run from the repository root.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install 'numpy==2.5.5' 'cupy-cuda13x==14.2.0'
python3.9 -m venv .venv-data
.venv-data/bin/python -m pip install 'numpy==1.24.4' 'scipy==1.11.4' \
    'Cython==3.0.9' 'threadpoolctl==3.7.0' 'setuptools==80.10.2'
```

## Check correctness

The checks generate synthetic inputs. On the course cluster, request a GPU shell for the CUDA check and benchmarks.

```bash
bash run_tm_checks.sh --cpu-only

srun -p class2 -N 1 -n 1 -c 4 --hint=nomultithread --gres=gpu:1 -t 00:15:00 --pty bash
bash run_tm_checks.sh
```

## Run the benchmarks

[Prepare the 5 ms inputs](docs/prepare-inputs.md) or use an existing prepared directory. Run the commands from the repository root on the GPU node.

```bash
data="$PWD/runspace/inputs"
bash run_tm_offline_comparison.sh "$data"
bash run_tm_online_comparison.sh --prepared "$data" --compare-selected \
    --cpu-threads 4 --repeats 3 --gpu-variants \
    split_dense_graph dense_graph packed_sparse_graph sparse_graph \
    tiled_sparse_original_graph tiled_sparse_graph persistent_coordinated_tiled
```

Results are written to `runspace/`. See [archived results](results/), [implementation notes](docs/implementation.md), and the [original NeuroLobe documentation](docs/NeuroLobe.md).
