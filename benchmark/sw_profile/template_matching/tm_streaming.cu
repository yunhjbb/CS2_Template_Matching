namespace {

__device__ void write_score(int template_id, int templates, int width, int neurons, int slot,
                            int window_index, const long long* weight_sum,
                            const long long* weight_variance, const long long* totals,
                            int* partials, int* all_dots, float* result) {
    const int position = template_id * width + slot;
    const int dot = partials[position];
    partials[position] = 0;
    if (window_index < 0) {
        return;
    }
    all_dots[window_index * templates + template_id] = dot;
    const int dimension = width * neurons;
    const double sum = totals[0];
    const double variance = dimension * static_cast<double>(totals[1]) - sum * sum;
    const double denominator = weight_variance[template_id] * variance;
    const double numerator = dimension * static_cast<double>(dot) - weight_sum[template_id] * sum;
    result[template_id] = denominator > 0.0 ? static_cast<float>(numerator * numerator / denominator)
                                          : __int_as_float(0x7fc00000);
}

}  // namespace

extern "C" __global__ void ingest_frame(const int* frame, int neurons, int width, int slot,
                                        int sparse, int* active, int* active_count,
                                        long long* history, long long* totals) {
    // The current frame is small; one thread owns its event list and rolling moments.
    long long sum = 0;
    long long squares = 0;
    int count = 0;
    for (int n = 0; n < neurons; ++n) {
        const int value = frame[n];
        sum += value;
        squares += static_cast<long long>(value) * value;
        if (sparse && value != 0) {
            active[count++] = n;
        }
    }
    *active_count = count;
    totals[0] += sum - history[slot];
    totals[1] += squares - history[width + slot];
    history[slot] = sum;
    history[width + slot] = squares;
}

extern "C" __global__ void update_partials(const int* frame, const int* reversed_weights,
                                          const int* active, const int* active_count,
                                          int neurons, int width, int slot, int sparse, int* partials) {
    const int delay = blockIdx.x * blockDim.x + threadIdx.x;
    if (delay >= width) {
        return;
    }

    const int template_id = blockIdx.y;
    const int* weight = reversed_weights + template_id * neurons * width;
    const int entries = sparse ? *active_count : neurons;
    int sum = 0;
    for (int i = 0; i < entries; ++i) {
        const int n = sparse ? active[i] : i;
        sum += frame[n] * weight[n * width + delay];
    }
    int destination = slot + delay;
    if (destination >= width) {
        destination -= width;
    }
    // Lanes have distinct destinations and frames are ordered in one stream.
    partials[template_id * width + destination] += sum;
}

extern "C" __global__ void finish_frame(int templates, int width, int neurons, int slot,
                                       int window_index, const long long* weight_sum,
                                       const long long* weight_variance, const long long* totals,
                                       int* partials, int* all_dots, float* result) {
    const int template_id = threadIdx.x;
    if (template_id >= templates) {
        return;
    }

    write_score(template_id, templates, width, neurons, slot, window_index, weight_sum,
                weight_variance, totals, partials, all_dots, result);
}

namespace {

enum FrameStage { full_frame, frame_stats, frame_dots, frame_score };

template <bool sparse, bool packed = false, FrameStage stage = full_frame>
__device__ void fused_update(const int* frame, const int* reversed_weights,
                             int neurons, int width, int templates, int slot, int window_index,
                             long long* history, long long* totals,
                             const long long* weight_sum, const long long* weight_variance,
                             int* partials, int* all_dots, float* result, int* active, int* count,
                             const int* packed_indices = nullptr, int packed_count = 0) {
    const int template_id = blockIdx.x;
    long long* local_history = history + template_id * 2 * width;
    long long* local_totals = totals + 2 * template_id;
    if ((stage == full_frame || stage == frame_stats) && threadIdx.x == 0) {
        long long sum = 0;
        long long squares = 0;
        int active_count = 0;
        const int input_count = packed ? packed_count : neurons;
        for (int n = 0; n < input_count; ++n) {
            const int value = frame[n];
            sum += value;
            squares += static_cast<long long>(value) * value;
            if constexpr (sparse && !packed) {
                if (value != 0) {
                    active[active_count++] = n;
                }
            }
        }
        if constexpr (sparse && !packed) {
            // NVRTC can load packed indices in groups while unrolling the scoring loop.
            // Defined padding keeps those group loads in bounds, including for short lists.
            for (int i = 0; i < 4; ++i) {
                active[active_count + i] = 0;
            }
            *count = active_count;
        }
        local_totals[0] += sum - local_history[slot];
        local_totals[1] += squares - local_history[width + slot];
        local_history[slot] = sum;
        local_history[width + slot] = squares;
    }
    if constexpr (stage == full_frame) {
        __syncthreads();
    }

    if constexpr (stage == full_frame || stage == frame_dots) {
        const int entries = packed ? packed_count : (sparse ? *count : neurons);
        const int* weight = reversed_weights + template_id * neurons * width;
        for (int delay = threadIdx.x; delay < width; delay += blockDim.x) {
            int dot = 0;
            for (int i = 0; i < entries; ++i) {
                const int n = packed ? packed_indices[i] : (sparse ? active[i] : i);
                dot += frame[packed ? i : n] * weight[n * width + delay];
            }
            int destination = slot + delay;
            if (destination >= width) {
                destination -= width;
            }
            partials[template_id * width + destination] += dot;
        }
    }
    if constexpr (stage == full_frame) {
        __syncthreads();
    }
    if ((stage == full_frame || stage == frame_score) && threadIdx.x == 0) {
        write_score(template_id, templates, width, neurons, slot, window_index, weight_sum,
                    weight_variance, local_totals, partials, all_dots, result);
    }
}

}  // namespace

template <bool sparse, bool graphed, int stage = 0>
__global__ void fused_frame(const int* frame, const int* reversed_weights,
                            int neurons, int width, int templates, int slot, int window_index,
                            const int* tick, long long* history, long long* totals,
                            const long long* weight_sum, const long long* weight_variance,
                            int* partials, int* all_dots, float* result) {
    extern __shared__ int active[];
    __shared__ int count;
    if constexpr (graphed) {
        const int frame_index = *tick;
        slot = frame_index % width;
        window_index = frame_index - width + 1;
    }
    fused_update<sparse, false, static_cast<FrameStage>(stage)>(
                         frame, reversed_weights, neurons, width, templates, slot, window_index,
                         history, totals, weight_sum, weight_variance, partials, all_dots, result, active, &count);
}

extern "C" __global__ void advance_tick(int* tick) {
    *tick += 1;
}

extern "C" __global__ void packed_online_frame(const int* values, const int* indices, int entries,
    const int* reversed_weights, int neurons, int width, int templates, const int* tick,
    long long* history, long long* totals, const long long* weight_sum, const long long* weight_variance,
    int* partials, int* all_dots, float* result) {
    const int frame_index = *tick;
    fused_update<true, true>(values, reversed_weights, neurons, width, templates, frame_index % width,
        frame_index - width + 1, history, totals, weight_sum, weight_variance, partials, all_dots, result,
        nullptr, nullptr, indices, entries);
}

namespace {

constexpr int online_template_tile = 16;

// Each block owns a disjoint range of delays for a group of templates.
template <bool cached, bool transposed = true>
__device__ void tiled_online_update(
    const int* frame, const int* weights, int neurons, int width, int templates,
    int frame_index, int delay_tile, long long* history, long long* totals,
    const long long* weight_sum, const long long* weight_variance,
    int* partials, int* all_dots, float* result, int* active, int* count,
    const unsigned char* tile_weights) {
    const int template_id = blockIdx.y * online_template_tile + threadIdx.x % online_template_tile;
    const int slot = frame_index % width;

    if (threadIdx.x == 0) {
        int size = 0;
        long long sum = 0;
        long long squares = 0;
        for (int n = 0; n < neurons; ++n) {
            const int value = frame[n];
            if (value != 0) {
                active[size++] = n;
                sum += value;
                squares += static_cast<long long>(value) * value;
            }
        }
        for (int i = 0; i < 4; ++i) {
            active[size + i] = 0;
        }
        *count = size;
        if (blockIdx.x == 0) {
            long long* group_history = history + blockIdx.y * 2 * width;
            long long* group_totals = totals + blockIdx.y * 2;
            group_totals[0] += sum - group_history[slot];
            group_totals[1] += squares - group_history[width + slot];
            group_history[slot] = sum;
            group_history[width + slot] = squares;
        }
    }
    __syncthreads();

    const int first = blockIdx.x * delay_tile;
    const int stop = min(first + delay_tile, width);
    if (template_id < templates) {
        for (int delay = first + threadIdx.x / online_template_tile; delay < stop;
             delay += blockDim.x / online_template_tile) {
            int dot = 0;
            for (int i = 0; i < *count; ++i) {
                const int n = active[i];
                if constexpr (cached) {
                    const int local = ((n * (stop - first) + delay - first) * online_template_tile)
                                      + threadIdx.x % online_template_tile;
                    dot += frame[n] * tile_weights[local];
                } else {
                    const int cell = n * width + delay;
                    dot += frame[n] * weights[transposed ? cell * templates + template_id
                                                         : template_id * neurons * width + cell];
                }
            }
            const int destination = slot + delay < width ? slot + delay : slot + delay - width;
            partials[destination * templates + template_id] += dot;
        }
    }
    __syncthreads();

    if (blockIdx.x == 0 && threadIdx.x < online_template_tile && template_id < templates) {
        const int position = slot * templates + template_id;
        const int dot = partials[position];
        partials[position] = 0;
        const int window = frame_index - width + 1;
        if (window >= 0) {
            const long long* group_totals = totals + blockIdx.y * 2;
            const double sum = group_totals[0];
            const int dimension = neurons * width;
            const double variance = dimension * static_cast<double>(group_totals[1]) - sum * sum;
            const double denominator = weight_variance[template_id] * variance;
            const double numerator = dimension * static_cast<double>(dot) - weight_sum[template_id] * sum;
            all_dots[window * templates + template_id] = dot;
            result[template_id] = denominator > 0.0 ? static_cast<float>(numerator * numerator / denominator)
                                                    : __int_as_float(0x7fc00000);
        }
    }
}

__device__ unsigned int read_host_doorbell(const unsigned int* address) {
    unsigned int value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ void acknowledge_host(unsigned int* address, unsigned int ticket) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(address), "r"(ticket) : "memory");
}

__device__ unsigned int read_device_doorbell(const unsigned int* address) {
    unsigned int value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ void publish_device(unsigned int* address, unsigned int value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
}

__device__ unsigned int complete_device_block(unsigned int* address) {
    unsigned int previous;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(previous) : "l"(address) : "memory");
    return previous;
}

template <bool vector_output>
__device__ void publish_scores(float* host_scores, const float* source, int templates) {
    int i = 0;
    if constexpr (vector_output) {
        for (; i + 4 <= templates; i += 4) {
            float4 values;
            // The last block can read scores produced on other SMs.
            asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                         : "=f"(values.x), "=f"(values.y), "=f"(values.z), "=f"(values.w)
                         : "l"(source + i) : "memory");
            *reinterpret_cast<float4*>(host_scores + i) = values;
        }
    }
    const volatile float* completed_scores = source;
    for (; i < templates; ++i) {
        host_scores[i] = completed_scores[i];
    }
}

}  // namespace

template <bool transposed>
__global__ void tiled_online_frame(
    const int* frame, const int* weights, int neurons, int width, int templates,
    const int* tick, long long* history, long long* totals,
    const long long* weight_sum, const long long* weight_variance,
    int* partials, int* all_dots, float* result) {
    extern __shared__ int active[];
    __shared__ int count;
    tiled_online_update<false, transposed>(frame, weights, neurons, width, templates, *tick, 32, history, totals,
                               weight_sum, weight_variance, partials, all_dots, result, active, &count,
                               nullptr);
}

template <bool tiled, bool coordinated, bool cached, bool vector_output>
__global__ void persistent_online(
    const int* incoming, const unsigned int* command, unsigned int* completed, float* host_scores,
    int* device_frame, unsigned int* device_ticket, unsigned int* device_completed,
    const int* weights, int neurons, int width, int templates, int frames, int delay_tile,
    unsigned long long idle_limit, unsigned int poll_ns, long long* history, long long* totals,
    const long long* weight_sum, const long long* weight_variance,
    int* partials, int* all_dots, float* result) {
    extern __shared__ int shared[];
    int* frame = shared;
    int* active = shared + neurons;
    __shared__ unsigned int arrived;
    __shared__ int count;
    const int block = blockIdx.y * gridDim.x + blockIdx.x;
    const int blocks = gridDim.x * gridDim.y;
    auto* tile_weights = reinterpret_cast<unsigned char*>(active + neurons + 4);
    if constexpr (cached) {
        const auto* compact_weights = reinterpret_cast<const unsigned char*>(weights);
        const int first_delay = blockIdx.x * delay_tile;
        const int local_delays = min(first_delay + delay_tile, width) - first_delay;
        const int tile_cells = neurons * local_delays * online_template_tile;
        for (int i = threadIdx.x; i < tile_cells; i += blockDim.x) {
            const int n = i / (local_delays * online_template_tile);
            const int delay = (i / online_template_tile) % local_delays + first_delay;
            const int k = blockIdx.y * online_template_tile + i % online_template_tile;
            tile_weights[i] = k < templates ? compact_weights[(n * width + delay) * templates + k] : 0;
        }
        __syncthreads();
    }

    for (int index = 0; index < frames; ++index) {
        // The mailbox starts at zero. In a coordinated launch, one block
        // polls host memory and passes each arrival to the other blocks on device.
        const unsigned int ticket = index + 1;
        if (threadIdx.x == 0) {
            const unsigned long long start = clock64();
            unsigned int actual;
            do {
                actual = coordinated && block != 0 ? read_device_doorbell(device_ticket)
                                                   : read_host_doorbell(command);
                if (actual == ticket || actual == 0xffffffffu) {
                    break;
                }
                __nanosleep(poll_ns);
            } while (clock64() - start < idle_limit);
            arrived = actual == ticket;
            if constexpr (coordinated) {
                if (!arrived && block == 0) {
                    publish_device(device_ticket, 0xffffffffu);
                }
            }
        }
        __syncthreads();
        if (!arrived) {
            return;
        }
        if constexpr (coordinated) {
            if (block == 0) {
                for (int n = threadIdx.x; n < neurons; n += blockDim.x) {
                    device_frame[n] = incoming[n];
                }
                __threadfence();
                __syncthreads();
                // Publish only after all of this bin's counts are visible.
                if (threadIdx.x == 0) {
                    publish_device(device_ticket, ticket);
                }
            }
        }
        for (int n = threadIdx.x; n < neurons; n += blockDim.x) {
            frame[n] = coordinated ? device_frame[n] : incoming[n];
        }
        __syncthreads();
        if constexpr (tiled) {
            tiled_online_update<cached>(frame, weights, neurons, width, templates, index, delay_tile,
                                        history, totals, weight_sum, weight_variance, partials, all_dots, result,
                                        active, &count, tile_weights);
        } else {
            fused_update<true>(frame, weights, neurons, width, templates, index % width, index - width + 1,
                               history, totals, weight_sum, weight_variance, partials, all_dots, result,
                               active, &count);
        }
        if constexpr (coordinated && tiled) {
            if (blockIdx.x == 0 && threadIdx.x < online_template_tile) {
                __threadfence();
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if constexpr (coordinated) {
                if (complete_device_block(device_completed) == blocks - 1) {
                    if (index >= width - 1) {
                        publish_scores<vector_output>(host_scores, result, templates);
                    }
                    publish_device(device_completed, 0);
                    // The host can reuse the mailbox as soon as it sees this ticket.
                    acknowledge_host(completed, ticket);
                }
            } else {
                if (index >= width - 1) {
                    if constexpr (!tiled) {
                        host_scores[blockIdx.x] = result[blockIdx.x];
                    } else if (blockIdx.x == 0) {
                        const int first = blockIdx.y * online_template_tile;
                        for (int i = first; i < min(first + online_template_tile, templates); ++i) {
                            host_scores[i] = result[i];
                        }
                    }
                }
                acknowledge_host(completed + block, ticket);
            }
        }
    }
}

template <typename T>
__global__ void library_online_frame(
    const int* frame, const T* increments, int neurons, int width, int templates,
    const int* tick, long long* history, long long* totals,
    const long long* weight_sum, const long long* weight_variance,
    int* partials, int* all_dots, float* result) {
    const int template_id = blockIdx.x;
    const int frame_index = *tick;
    const int slot = frame_index % width;
    long long* local_history = history + template_id * 2 * width;
    long long* local_totals = totals + template_id * 2;
    for (int delay = threadIdx.x; delay < width; delay += blockDim.x) {
        const int destination = slot + delay < width ? slot + delay : slot + delay - width;
        partials[template_id * width + destination] += static_cast<int>(increments[template_id * width + delay]);
    }
    if (threadIdx.x == 0) {
        long long sum = 0;
        long long squares = 0;
        for (int n = 0; n < neurons; ++n) {
            const int value = frame[n];
            sum += value;
            squares += static_cast<long long>(value) * value;
        }
        local_totals[0] += sum - local_history[slot];
        local_totals[1] += squares - local_history[width + slot];
        local_history[slot] = sum;
        local_history[width + slot] = squares;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        write_score(template_id, templates, width, neurons, slot, frame_index - width + 1,
                    weight_sum, weight_variance, local_totals, partials, all_dots, result);
    }
}
