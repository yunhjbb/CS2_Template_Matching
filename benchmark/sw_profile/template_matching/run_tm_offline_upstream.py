"""Measure the two NeuroLobe reference paths on the prepared offline input."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cupy as cp
import numpy as np
from run_tm_offline_three_way import (
    UPSTREAM_REVISION, build_public_cpu, check, public_gpu_cached, public_gpu_template_cache,
)
import run_tm_offline_three_way as reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-python", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["bin5_original", "bin5_keep25_seed0"])
    parser.add_argument("--warmups", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if min(args.warmups, args.repeats) < 1:
        parser.error("warmups and repeats must be positive")
    prepared, out = args.prepared.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases, warmups, repeats = args.cases, args.warmups, args.repeats
    repo = Path(reference.__file__).resolve().parents[3]
    revision = UPSTREAM_REVISION
    python = str(args.cpu_python.absolute())
    cpu_source = build_public_cpu(repo, out, python, revision=revision)
    command = [python, "-u", reference.__file__, "--cpu-worker", str(cpu_source), "--cached-templates"]
    variants = ("neurolobe_cpu", "neurolobe_gpu")
    metadata = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "commit": revision,
        "cpu_patch": "Include the first complete window by changing t_shift > 0 to t_shift >= 0.",
        "cpu_threads": 1,
        "timing": "pre-binned host input to host scores with template quantities cached",
        "warmups": warmups,
        "repeats": repeats,
        "fixtures": {name: hashlib.sha256((prepared / f"{name}.npz").read_bytes()).hexdigest()
                     for name in cases},
    }
    (out / "upstream_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    with ((out / "upstream_timings.csv").open("w", newline="") as raw_file,
          (out / "upstream_summary.csv").open("w", newline="") as summary_file,
          (out / "upstream_cpu.log").open("w") as cpu_log):
        fields = ("case", "variant", "repeat", "elapsed_ms", "scores", "max_abs_error")
        raw = csv.DictWriter(raw_file, fieldnames=fields)
        raw.writeheader()
        summaries = csv.DictWriter(summary_file, fieldnames=(
            "case", "variant", "repeats", "median_ms", "min_ms", "max_ms", "scores", "max_abs_error"))
        summaries.writeheader()
        for case in cases:
            with np.load(prepared / f"{case}.npz") as fixture:
                binned, weights, expected = (fixture[key] for key in ("binned", "weights", "scores"))
            cache = public_gpu_template_cache(cp, weights)
            cp.cuda.get_current_stream().synchronize()
            np.savez(cpu_source / "inputs.npz", binned=binned, weights=weights, expected=expected)
            results = {name: [] for name in variants}
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=cpu_log, text=True) as cpu:
                try:
                    for i in range(warmups + repeats):
                        order = variants if i % 2 == 0 else variants[::-1]
                        for variant in order:
                            if variant == "neurolobe_cpu":
                                cpu.stdin.write("run\n")
                                cpu.stdin.flush()
                                line = cpu.stdout.readline()
                                if not line:
                                    raise RuntimeError(f"Upstream CPU failed; see {cpu_log.name}")
                                row = json.loads(line)
                            else:
                                start = perf_counter_ns()
                                scores = public_gpu_cached(cp, binned, cache)
                                row = check(scores, expected, (perf_counter_ns() - start) / 1e6, variant)
                            if i >= warmups:
                                raw.writerow(dict(case=case, variant=variant, repeat=i - warmups + 1, **row))
                                results[variant].append(row)
                finally:
                    cpu.stdin.close()
                    cpu.wait()
            if cpu.returncode:
                raise RuntimeError(f"Upstream CPU exited with status {cpu.returncode}")
            for variant, rows in results.items():
                times = [r["elapsed_ms"] for r in rows]
                summaries.writerow(dict(case=case, variant=variant, repeats=len(times), median_ms=median(times),
                                        min_ms=min(times), max_ms=max(times), scores=rows[0]["scores"],
                                        max_abs_error=max(r["max_abs_error"] for r in rows)))
                print(f"{case} {variant}: {median(times):.3f} ms ({len(times)} verified repetitions)", flush=True)
            raw_file.flush()
            summary_file.flush()


if __name__ == "__main__":
    main()
