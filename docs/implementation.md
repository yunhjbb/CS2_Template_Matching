# Implementation notes

The public reference code sits in [`cpu/`](../benchmark/sw_profile/template_matching/cpu/) and [`gpu/`](../benchmark/sw_profile/template_matching/gpu/). The upstream timing runner builds the pinned Cython revision with the first-window boundary correction. The local Cython source also handles zero-variance inputs for the synthetic checks. Project CUDA and C++ implementations sit alongside those directories.

## Offline data layout

The input `binned[t,c]` stores spike counts for time bin `t` and neuron `c`. The center of the offline CUDA path is `score_tiled` in [`tm_fused_scores.cu`](../benchmark/sw_profile/template_matching/tm_fused_scores.cu). A 128-thread block handles one window and up to 16 templates. Groups of 16 neighboring threads process different templates at the same input position. The eight groups split the input positions.

| Stage | Benchmark variant | Input and scoring |
| --- | --- | --- |
| 0 | `zero_tiled_dense` | Dense input. Separate kernels compute dot products, input sums and square sums, and the final score. |
| 1 | `fusion_dense` | Same tiled dot-product mapping. A single kernel computes all three stages. |
| 1+2 | `fusion_window_csr` | One CSR row per window. Rows store window-relative indices and spike counts. The same kernel accumulates and normalizes the score. |
| 1+2′ | `fusion_shared_events` | A prefix array and one chronological list of absolute event indices serve all windows. Template weights remain template-major. |
| 1+2′+3 | `fusion_shared_events_transposed` | The same shared input and thread mapping, with contiguous template weights for the 16 neighboring threads. |

With an inclusive prefix array `P`, window `[a,b)` reads `events[first:P[b-1]]`, where `first` is zero for `a=0` and `P[a-1]` otherwise. The template position for event `p` is `p-a`. Before transposition the weight offset is `template * window_elements + position`. After transposition it is `position * template_count + template`. The per-window CSR variant in the ablation uses the custom fused CUDA scorer. The separate cuSPARSE baseline uses library SpMM followed by score normalization.

The 5 ms CPU baseline in [`run_tm_cpu_reference_bench.py`](../benchmark/sw_profile/template_matching/run_tm_cpu_reference_bench.py) computes all window dot products by FFT cross-correlation along time. It caches the spectra of the reversed templates, sums the products of the spectra across neurons, and takes one inverse transform per template. Two prefix arrays supply the input sum and square sum for each window. The cache benchmark reports the one-time template setup and the batch runtime separately.

## Online scoring and handoff

All matched online variants maintain a ring of partial dot products. An arrival at bin `t` accumulates its contribution for every delay `d` in slot `(t+d) % window_width`. After warm-up, the completed slot is normalized, emitted, and cleared. The window sum and square sum subtract the outgoing bin and add the incoming bin. An empty arrival still advances the ring and updates the moments.

| Stage | Benchmark variant | Per-arrival work |
| --- | --- | --- |
| 0 | `split_dense_graph` | A captured graph runs separate rolling-moment, dot-product and normalization kernels. |
| 1 | `dense_graph` | One fused scoring kernel inside the captured graph. |
| 1+2 | `packed_sparse_graph` | The host selects active neuron indices and spike counts before submission. |
| 1+2′ | `sparse_graph` | Each CUDA block selects active neurons from the dense bin in shared memory. |
| 1+2′, tiled | `tiled_sparse_original_graph` | Tiled control with the original template layout. |
| 1+2′+3 | `tiled_sparse_graph` | Tiled active selection with transposed template weights. |
| 1+2′+3+4 | `persistent_coordinated_tiled` | The tiled scoring runs in blocks launched once for the replay. |

For the persistent variant, the CPU writes a bin to mapped pinned memory and publishes its sequence number. One coordinating CUDA block waits for the host ticket, stages the counts in device memory and publishes a device ticket for the other blocks. The last block publishes the finished ticket after the scores are ready. The host waits for that ticket before reading the scores or reusing the mailbox.

The online cuSPARSE variant uses a one-row CSR descriptor for the arriving bin. Its SpMM call produces template–delay increments, then a CUDA kernel adds those increments to the ring and computes the completed scores.
