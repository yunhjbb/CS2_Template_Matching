# Archived measurements

These summaries come from the report's benchmark runs on Slurm node `a01` with an NVIDIA TITAN RTX. Rerunning the scripts writes new results under `runspace/`.

| Files | Original run | How to read |
| --- | --- | --- |
| [Offline summaries](offline/) | `tm_offline_full_baselines.w4kWGC` | Batch medians are in milliseconds. For the optimized CPU row in the main table, use the 5 ms FFT rows with `cached_template=True`. |
| [Online summary](online/summary.csv) | `tm_online_comparison.NInVjI` | Three paced replays per implementation. Latencies are in microseconds. |
| [Offline layout counters](offline/layout_counters.csv) | `tm_fusion_profile.wS3DaD` | Nsight Compute sums for the original 5 ms batch. Both kernels use the same thread mapping. |
| [Online profiler summaries](online-profile/) | `tm_online_reprofile.KqxHO8` | Nsight Systems stage timings and separate paced/unpaced replay summaries. Profiler runs are separate from the online latency table. |
