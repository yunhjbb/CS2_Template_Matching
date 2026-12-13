namespace {

constexpr int threads = 128;

__device__ void reduce(int* sums, int lane) {
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" __global__ void template_stats(const int* weights, int elements,
                                           long long* totals, long long* variance) {
    const int lane = threadIdx.x;
    const int* weight = weights + blockIdx.x * elements;
    int total = 0;
    int squares = 0;
    for (int i = lane; i < elements; i += threads) {
        const int value = weight[i];
        total += value;
        squares += value * value;
    }
    __shared__ int sums[threads];
    sums[lane] = total;
    reduce(sums, lane);
    if (lane == 0) {
        totals[blockIdx.x] = sums[0];
    }
    __syncthreads();
    sums[lane] = squares;
    reduce(sums, lane);
    if (lane == 0) {
        const long long t = totals[blockIdx.x];
        variance[blockIdx.x] = static_cast<long long>(elements) * sums[0] - t * t;
    }
}

extern "C" __global__ void scatter_events(const int* input, const int* prefix,
                                            int elements, int* events) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements && input[i] != 0) {
        events[prefix[i] - 1] = i;
    }
}

namespace {

__device__ void write_score(int output, int template_id, int elements, int dot, int sum, int squares,
                            const long long* weight_sum, const long long* weight_variance,
                            int* products, float* scores) {
    const double value = sum;
    const double variance = elements * static_cast<double>(squares) - value * value;
    const double denominator = weight_variance[template_id] * variance;
    const double numerator = elements * static_cast<double>(dot) - weight_sum[template_id] * value;
    products[output] = dot;
    scores[output] = denominator > 0.0 ? static_cast<float>(numerator * numerator / denominator)
                                       : __int_as_float(0x7fc00000);
}

template <bool warp_reduction>
__device__ void score_window(const int* input, const int* weights,
                             const int* events, const int* offsets,
                             const long long* weight_sum, const long long* weight_variance,
                             int neurons, int width, int windows, int mode,
                             int* products, float* scores) {
    const int lane = threadIdx.x;
    const int window = blockIdx.x;
    const int template_id = blockIdx.y;
    const int elements = neurons * width;
    const int start = window * neurons;
    const int* weight = weights + template_id * elements;
    int dot = 0;
    int sum = 0;
    int squares = 0;
    if (mode == 0) {
        for (int i = lane; i < elements; i += threads) {
            const int value = input[start + i];
            dot += value * weight[i];
            sum += value;
            squares += value * value;
        }
    } else {
        const int first = mode == 1 ? offsets[window] : (start == 0 ? 0 : offsets[start - 1]);
        const int end = mode == 1 ? offsets[window + width] : offsets[start + elements - 1];
        for (int i = first + lane; i < end; i += threads) {
            const int index = events[i];
            const int value = input[index];
            dot += value * weight[index - start];
            sum += value;
            squares += value * value;
        }
    }
    constexpr int warp_width = 32;
    constexpr int partials = warp_reduction ? threads / warp_width : threads;
    __shared__ int partial_dot[partials];
    __shared__ int partial_sum[partials];
    __shared__ int partial_squares[partials];
    if constexpr (warp_reduction) {
        const int warp_lane = lane % warp_width;
#pragma unroll
        for (int stride = warp_width / 2; stride > 0; stride /= 2) {
            const int next_dot = __shfl_down_sync(0xffffffffu, dot, stride);
            const int next_sum = __shfl_down_sync(0xffffffffu, sum, stride);
            const int next_squares = __shfl_down_sync(0xffffffffu, squares, stride);
            if (warp_lane < stride) {
                dot += next_dot;
                sum += next_sum;
                squares += next_squares;
            }
        }
        if (warp_lane == 0) {
            const int warp = lane / warp_width;
            partial_dot[warp] = dot;
            partial_sum[warp] = sum;
            partial_squares[warp] = squares;
        }
        __syncthreads();
        if (lane == 0) {
            for (int warp = 1; warp < partials; ++warp) {
                dot += partial_dot[warp];
                sum += partial_sum[warp];
                squares += partial_squares[warp];
            }
        }
    } else {
        partial_dot[lane] = dot;
        partial_sum[lane] = sum;
        partial_squares[lane] = squares;
        __syncthreads();
        for (int stride = threads / 2; stride > 0; stride /= 2) {
            if (lane < stride) {
                partial_dot[lane] += partial_dot[lane + stride];
                partial_sum[lane] += partial_sum[lane + stride];
                partial_squares[lane] += partial_squares[lane + stride];
            }
            __syncthreads();
        }
        if (lane == 0) {
            dot = partial_dot[0];
            sum = partial_sum[0];
            squares = partial_squares[0];
        }
    }
    if (lane == 0) {
        const int output = template_id * windows + window;
        write_score(output, template_id, elements, dot, sum, squares, weight_sum, weight_variance, products, scores);
    }
}

}  // namespace

extern "C" __global__ void fused_scores(const int* input, const int* weights,
                                        const int* events, const int* offsets,
                                        const long long* weight_sum, const long long* weight_variance,
                                        int neurons, int width, int windows, int mode,
                                        int* products, float* scores) {
    score_window<false>(input, weights, events, offsets, weight_sum, weight_variance,
                        neurons, width, windows, mode, products, scores);
}

extern "C" __global__ void fused_scores_warp(const int* input, const int* weights,
                                             const int* events, const int* offsets,
                                             const long long* weight_sum, const long long* weight_variance,
                                             int neurons, int width, int windows, int mode,
                                             int* products, float* scores) {
    score_window<true>(input, weights, events, offsets, weight_sum, weight_variance,
                       neurons, width, windows, mode, products, scores);
}

namespace {

enum class TiledInput { events, window_csr, dense };

// Each group of 16 lanes reads one input position for 16 adjacent templates.
// The remaining lane dimension partitions the positions within the window.
template <bool transposed, TiledInput layout = TiledInput::events, bool dot_only = false>
__device__ void score_tiled(const int* input, const int* weights, const int* events, const int* offsets,
                            const long long* weight_sum, const long long* weight_variance,
                            int neurons, int width, int windows, int templates, int* products, float* scores) {
    constexpr int template_tile = 16;
    constexpr int event_lanes = threads / template_tile;
    const int lane = threadIdx.x;
    const int template_lane = lane % template_tile;
    const int event_lane = lane / template_tile;
    const int template_id = blockIdx.y * template_tile + template_lane;
    const int window = blockIdx.x;
    const int elements = neurons * width;
    const int start = window * neurons;
    int first;
    int end;
    if constexpr (layout == TiledInput::window_csr) {
        first = offsets[window];
        end = offsets[window + 1];
    } else if constexpr (layout == TiledInput::dense) {
        first = 0;
        end = elements;
    } else {
        // Inclusive prefix counts bound the window's slice of the shared event list.
        first = start == 0 ? 0 : offsets[start - 1];
        end = offsets[start + elements - 1];
    }

    int dot = 0;
    int sum = 0;
    int squares = 0;
    for (int i = first + event_lane; i < end; i += event_lanes) {
        int cell;
        int value;
        if constexpr (layout == TiledInput::window_csr) {
            cell = events[i];
            value = input[i];
        } else if constexpr (layout == TiledInput::dense) {
            cell = i;
            value = input[start + i];
        } else {
            const int index = events[i];
            cell = index - start;
            value = input[index];
        }
        if (template_id < templates) {
            const int weight_index = transposed ? cell * templates + template_id : template_id * elements + cell;
            dot += value * weights[weight_index];
        }
        if constexpr (!dot_only) {
            if (template_lane == 0) {
                sum += value;
                squares += value * value;
            }
        }
    }

    __shared__ int partial_dots[threads];
    __shared__ int partial_sums[event_lanes];
    __shared__ int partial_squares[event_lanes];
    partial_dots[lane] = dot;
    if constexpr (!dot_only) {
        if (template_lane == 0) {
            partial_sums[event_lane] = sum;
            partial_squares[event_lane] = squares;
        }
    }
    __syncthreads();
    if (event_lane == 0 && template_id < templates) {
        dot = 0;
        sum = 0;
        squares = 0;
#pragma unroll
        for (int i = 0; i < event_lanes; ++i) {
            dot += partial_dots[i * template_tile + template_lane];
            if constexpr (!dot_only) {
                sum += partial_sums[i];
                squares += partial_squares[i];
            }
        }
        const int output = template_id * windows + window;
        if constexpr (dot_only) {
            products[output] = dot;
        } else {
            write_score(output, template_id, elements, dot, sum, squares, weight_sum, weight_variance, products, scores);
        }
    }
}

}  // namespace

extern "C" __global__ void fused_scores_tiled(const int* input, const int* weights, const int* events,
                                              const int* offsets, const long long* weight_sum,
                                              const long long* weight_variance, int neurons, int width,
                                              int windows, int templates, int* products, float* scores) {
    score_tiled<true>(input, weights, events, offsets, weight_sum, weight_variance,
                      neurons, width, windows, templates, products, scores);
}

extern "C" __global__ void fused_scores_tiled_original_layout(
    const int* input, const int* weights, const int* events, const int* offsets,
    const long long* weight_sum, const long long* weight_variance,
    int neurons, int width, int windows, int templates, int* products, float* scores) {
    score_tiled<false>(input, weights, events, offsets, weight_sum, weight_variance,
                       neurons, width, windows, templates, products, scores);
}

extern "C" __global__ void fused_scores_tiled_csr(
    const int* values, const int* weights, const int* columns, const int* row_offsets,
    const long long* weight_sum, const long long* weight_variance, int neurons, int width,
    int windows, int templates, int* products, float* scores) {
    score_tiled<false, TiledInput::window_csr>(values, weights, columns, row_offsets,
        weight_sum, weight_variance, neurons, width, windows, templates, products, scores);
}

extern "C" __global__ void fused_scores_tiled_dense(
    const int* input, const int* weights, const int* events, const int* offsets,
    const long long* weight_sum, const long long* weight_variance, int neurons, int width,
    int windows, int templates, int* products, float* scores) {
    score_tiled<false, TiledInput::dense>(input, weights, events, offsets, weight_sum, weight_variance,
        neurons, width, windows, templates, products, scores);
}

extern "C" __global__ void dense_tiled_dot_only(const int* input, const int* weights,
    int neurons, int width, int windows, int templates, int* products) {
    score_tiled<false, TiledInput::dense, true>(input, weights, nullptr, nullptr, nullptr, nullptr,
        neurons, width, windows, templates, products, nullptr);
}

extern "C" __global__ void dense_tiled_window_stats(const int* input, int neurons, int width,
                                                     long long* sums, long long* square_sums) {
    constexpr int event_lanes = threads / 16;
    const int lane = threadIdx.x;
    const int elements = neurons * width;
    const int* window = input + blockIdx.x * neurons;
    __shared__ int partial_sums[event_lanes];
    __shared__ int partial_squares[event_lanes];
    if (lane % 16 == 0) {
        const int event_lane = lane / 16;
        int sum = 0;
        int squares = 0;
        for (int i = event_lane; i < elements; i += event_lanes) {
            const int value = window[i];
            sum += value;
            squares += value * value;
        }
        partial_sums[event_lane] = sum;
        partial_squares[event_lane] = squares;
    }
    __syncthreads();
    if (lane == 0) {
        int sum = 0;
        int squares = 0;
        for (int i = 0; i < event_lanes; ++i) {
            sum += partial_sums[i];
            squares += partial_squares[i];
        }
        sums[blockIdx.x] = sum;
        square_sums[blockIdx.x] = squares;
    }
}

extern "C" __global__ void dense_v1_dot_only(const int* input, const int* weights,
    int neurons, int width, int windows, int* products) {
    const int lane = threadIdx.x;
    const int elements = neurons * width;
    const int start = blockIdx.x * neurons;
    const int* weight = weights + blockIdx.y * elements;
    int dot = 0;
    for (int i = lane; i < elements; i += threads) {
        dot += input[start + i] * weight[i];
    }
    __shared__ int partial_dots[threads];
    partial_dots[lane] = dot;
    reduce(partial_dots, lane);
    if (lane == 0) {
        products[blockIdx.y * windows + blockIdx.x] = partial_dots[0];
    }
}

extern "C" __global__ void dense_window_stats(const int* input, int neurons, int width,
                                                long long* sums, long long* square_sums) {
    const int lane = threadIdx.x;
    const int elements = neurons * width;
    const int* window = input + blockIdx.x * neurons;
    int sum = 0;
    int squares = 0;
    for (int i = lane; i < elements; i += threads) {
        const int value = window[i];
        sum += value;
        squares += value * value;
    }
    __shared__ int partial_sums[threads];
    __shared__ int partial_squares[threads];
    partial_sums[lane] = sum;
    partial_squares[lane] = squares;
    __syncthreads();
    for (int stride = threads / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            partial_sums[lane] += partial_sums[lane + stride];
            partial_squares[lane] += partial_squares[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        const int output = blockIdx.y * gridDim.x + blockIdx.x;
        sums[output] = partial_sums[0];
        square_sums[output] = partial_squares[0];
    }
}
