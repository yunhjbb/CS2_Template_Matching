"""Prepare nested synthetic scale cases with the NeuroLobe Poisson workload model."""

import argparse
import json
from pathlib import Path

import numpy as np


SOURCE = Path(__file__).resolve().parent
DATA = SOURCE.parents[1] / "generate_workload" / "spike_generator" / "spiking_data"
BIN_MS = 5
SAMPLE_HZ = 1000
DUPLICATES = (1, 4, 10)


def generate_bins(samples, copies):
    import quantities as pq
    from elephant.spike_train_generation import NonStationaryPoissonProcess
    from neo.core import AnalogSignal
    from scipy.ndimage import gaussian_filter1d

    bins = np.zeros((samples.shape[0] // BIN_MS, samples.shape[1], copies), dtype=np.int32)
    rates = gaussian_filter1d(samples.astype(np.float32), 100000 / SAMPLE_HZ, axis=0) * SAMPLE_HZ
    for neuron in range(samples.shape[1]):
        if not np.any(rates[:, neuron]):
            continue
        signal = AnalogSignal(rates[:, neuron], units="Hz", sampling_rate=SAMPLE_HZ * pq.Hz)
        generator = NonStationaryPoissonProcess(signal)
        for copy in range(copies):
            # Match the public generator's integer sample times and binary occupancy.
            milliseconds = np.unique((generator._generate_spiketrain_as_array() * SAMPLE_HZ).astype(np.int32))
            if len(milliseconds) and (milliseconds[0] < 0 or milliseconds[-1] >= len(samples)):
                raise ValueError("Poisson spike outside the recording")
            np.add.at(bins[:, neuron, copy], milliseconds // BIN_MS, 1)
    return bins


def generate(output, seed):
    with np.load(DATA / "spikes_BUMP_max.npz") as archive:
        spikes = archive["input"]
    with np.load(DATA / "templates_BUMP.npz", allow_pickle=True) as archive:
        templates = [np.asarray(a[:5000]) for a in archive["template"].item().values()]
    np.random.seed(seed)  # Elephant uses NumPy's legacy global random stream.
    max_copies = max(DUPLICATES)
    counts = generate_bins(spikes, max_copies)
    weights = np.stack([generate_bins(t, max_copies) for t in templates])
    cases = []
    for copies in DUPLICATES:
        neurons = spikes.shape[1] * copies
        binned = np.ascontiguousarray(counts[:, :, :copies].reshape(counts.shape[0], neurons))
        template_weights = np.ascontiguousarray(weights[:, :, :, :copies].reshape(*weights.shape[:2], neurons))
        name = f"poisson_{neurons}_bin5"
        np.savez(output / f"{name}.npz", binned=binned, weights=template_weights)
        case = {"case": name, "bin_ms": BIN_MS, "retention_pct": 100, "seed": seed,
                "neurons": neurons, "active_bin_pct": 100 * np.count_nonzero(binned) / binned.size}
        cases.append(case)
        print(f"Generated {name}: {case['active_bin_pct']:.2f}% active")
    (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def add_reference(output):
    from run_cuda_sweep import reference

    manifest = output / "cases.json"
    cases = json.loads(manifest.read_text())
    for case in cases:
        path = output / f"{case['case']}.npz"
        with np.load(path) as archive:
            binned, weights = (archive[key] for key in ("binned", "weights"))
        dot, scores = reference(binned, weights)
        temp = output / f"{case['case']}.ready.npz"
        np.savez(temp, binned=binned, weights=weights, dot=dot, scores=scores)
        temp.replace(path)
        case["windows"] = scores.shape[1]
        print(f"Validated reference shape for {case['case']}: {scores.shape}")
    manifest.write_text(json.dumps(cases, indent=2) + "\n")


def subset(output, source, sizes):
    manifest = json.loads((source / "cases.json").read_text())
    largest = max(manifest, key=lambda case: case["neurons"])
    with np.load(source / f"{largest['case']}.npz") as archive:
        counts, weights = (archive[key] for key in ("binned", "weights"))
    original_neurons = 65
    copies = largest["neurons"] // original_neurons
    if largest["neurons"] != original_neurons * copies or counts.shape[1] != largest["neurons"]:
        raise ValueError("Expected balanced copies of the original 65 neurons")
    counts = counts.reshape(len(counts), original_neurons, copies)
    weights = weights.reshape(*weights.shape[:2], original_neurons, copies)
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for neurons in sizes:
        if neurons < original_neurons or neurons % original_neurons or neurons > largest["neurons"]:
            raise ValueError(f"Expected a multiple of 65 no larger than {largest['neurons']}: {neurons}")
        take = neurons // original_neurons
        binned = np.ascontiguousarray(counts[:, :, :take].reshape(len(counts), neurons))
        templates = np.ascontiguousarray(weights[:, :, :, :take].reshape(*weights.shape[:2], neurons))
        name = f"poisson_{neurons}_bin5"
        np.savez(output / f"{name}.npz", binned=binned, weights=templates)
        cases.append({"case": name, "bin_ms": BIN_MS, "retention_pct": 100, "seed": largest["seed"],
                      "neurons": neurons, "active_bin_pct": 100 * np.count_nonzero(binned) / binned.size,
                      "source_case": str(source.resolve() / f"{largest['case']}.npz")})
    (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "reference", "subset"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--neurons", nargs="+", type=int, default=[325, 390, 455, 520, 585])
    args = parser.parse_args()
    if args.stage == "generate":
        args.output.mkdir(parents=True, exist_ok=True)
        generate(args.output, args.seed)
    elif args.stage == "reference":
        add_reference(args.output)
    else:
        if args.source is None:
            parser.error("subset requires --source")
        subset(args.output, args.source, args.neurons)


if __name__ == "__main__":
    main()
