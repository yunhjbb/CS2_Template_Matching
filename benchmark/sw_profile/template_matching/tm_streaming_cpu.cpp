#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#include <omp.h>

namespace {

float normalized_score(int dot, int dimension, long long sum, long long squares,
                       long long template_sum, long long template_variance) {
    const double variance = dimension * static_cast<double>(squares) - static_cast<double>(sum) * sum;
    const double denominator = static_cast<double>(template_variance) * variance;
    const double numerator = dimension * static_cast<double>(dot) - static_cast<double>(template_sum) * sum;
    return denominator > 0.0 ? static_cast<float>(numerator * numerator / denominator)
                             : std::numeric_limits<float>::quiet_NaN();
}

void update_template(const int* __restrict__ frame, const int* __restrict__ weights,
                     const int* __restrict__ active, int active_count, int neurons, int width,
                     int slot, bool ready, long long sum, long long squares, long long template_sum,
                     long long template_variance, int* __restrict__ partials, int& dot, float& score) {
    const int contiguous = width - slot;
    for (int i = 0; i < active_count; ++i) {
        const int neuron = active[i];
        const int value = frame[neuron];
        const int* weight = weights + neuron * width;
        for (int shift = 0; shift < contiguous; ++shift) {
            partials[slot + shift] += value * weight[shift];
        }
        for (int shift = contiguous; shift < width; ++shift) {
            partials[shift - contiguous] += value * weight[shift];
        }
    }

    dot = partials[slot];
    partials[slot] = 0;
    if (ready) {
        score = normalized_score(dot, neurons * width, sum, squares, template_sum, template_variance);
    }
}

}  // namespace

extern "C" void tm_cpu_frame(const int* frame, const int* weights, int* active,
                              long long* history, long long* totals, const long long* template_sum,
                              const long long* template_variance, int* partials, int* dots, float* scores,
                              int neurons, int width, int templates, int slot, int ready, int threads) {
    long long sum = 0;
    long long squares = 0;
    int active_count = 0;
    for (int n = 0; n < neurons; ++n) {
        const int value = frame[n];
        sum += value;
        squares += static_cast<long long>(value) * value;
        if (value != 0) {
            active[active_count++] = n;
        }
    }
    totals[0] += sum - history[slot];
    totals[1] += squares - history[width + slot];
    history[slot] = sum;
    history[width + slot] = squares;

    auto update = [&](int k) {
        update_template(frame, weights + k * neurons * width, active, active_count, neurons, width,
                        slot, ready != 0, totals[0], totals[1], template_sum[k], template_variance[k],
                        partials + k * width, dots[k], scores[k]);
    };
    if (threads > 1) {
#pragma omp parallel for num_threads(threads)
        for (int k = 0; k < templates; ++k) {
            update(k);
        }
    } else {
        for (int k = 0; k < templates; ++k) {
            update(k);
        }
    }
}

namespace {

template <typename Storage>
struct TemplateEvent {
    Storage offset;
    Storage count;
};

template <typename Storage>
using NeuronEvents = std::vector<std::vector<TemplateEvent<Storage>>>;

template <typename Storage>
NeuronEvents<Storage> pack_template_events(const int* weights, int neurons, int width, int templates) {
    NeuronEvents<Storage> events(neurons);
    for (int neuron = 0; neuron < neurons; ++neuron) {
        for (int delay = 0; delay < width; ++delay) {
            for (int k = 0; k < templates; ++k) {
                const int count = weights[(k * neurons + neuron) * width + delay];
                if (count != 0) {
                    events[neuron].push_back({static_cast<Storage>(delay * templates + k),
                                              static_cast<Storage>(count)});
                }
            }
        }
    }
    return events;
}

template <typename Storage>
void sparse_frame(const int* frame, const NeuronEvents<Storage>& events, long long* history, long long* totals,
                  const long long* weight_sum, const long long* weight_variance, Storage* partials,
                  int* dots, float* scores, int neurons, int width, int templates, int slot, bool ready) {
    long long sum = 0;
    long long squares = 0;
    const int base = slot * templates;
    const int ring_size = width * templates;
    const int wrap = ring_size - base;
    for (int n = 0; n < neurons; ++n) {
        const int value = frame[n];
        if (value == 0) {
            continue;
        }
        sum += value;
        squares += static_cast<long long>(value) * value;
        const auto& entries = events[n];
        const auto pivot = std::lower_bound(entries.begin(), entries.end(), wrap,
            [](const TemplateEvent<Storage>& entry, int offset) { return entry.offset < offset; });
        for (auto entry = entries.begin(); entry != pivot; ++entry) {
            partials[base + entry->offset] += value * entry->count;
        }
        for (auto entry = pivot; entry != entries.end(); ++entry) {
            partials[entry->offset - wrap] += value * entry->count;
        }
    }
    totals[0] += sum - history[slot];
    totals[1] += squares - history[width + slot];
    history[slot] = sum;
    history[width + slot] = squares;
    for (int k = 0; k < templates; ++k) {
        dots[k] = partials[base + k];
        partials[base + k] = 0;
        if (ready) {
            scores[k] = normalized_score(dots[k], neurons * width, totals[0], totals[1],
                                         weight_sum[k], weight_variance[k]);
        }
    }
}

void pause_cpu() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

template <typename Update>
void replay_timed_frames(int frames, int width, std::int64_t interval_ns, std::int64_t spin_ns,
                         std::int64_t* times, Update update) {
    using Clock = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::nanoseconds;
    const auto epoch = Clock::now();
    for (int tick = 0; tick < frames; ++tick) {
        const auto target = epoch + Nanoseconds(interval_ns * tick);
        if (interval_ns > 0) {
            std::this_thread::sleep_until(target - Nanoseconds(spin_ns));
            while (Clock::now() < target) {
                pause_cpu();
            }
        }
        const auto start = Clock::now();
        const int window = tick - width + 1;
        update(tick, window);
        if (window >= 0) {
            const auto done = Clock::now();
            times[3 * window] = interval_ns * tick;
            times[3 * window + 1] = std::chrono::duration_cast<Nanoseconds>(start - epoch).count();
            times[3 * window + 2] = std::chrono::duration_cast<Nanoseconds>(done - epoch).count();
        }
    }
}

template <typename Storage, bool sparse>
void tail_replay(const int* binned, const int* weights, int* active, long long* history, long long* totals,
                 const long long* weight_sum, const long long* weight_variance, Storage* partials,
                 int* frame_dots, float* frame_scores, int* dots, float* scores, std::int64_t* times,
                 int frames, int neurons, int width, int templates, std::int64_t interval_ns, std::int64_t spin_ns) {
    const auto events = sparse ? pack_template_events<Storage>(weights, neurons, width, templates)
                               : NeuronEvents<Storage>{};
    replay_timed_frames(frames, width, interval_ns, spin_ns, times, [&](int tick, int window) {
        const int* frame = binned + tick * neurons;
        if constexpr (sparse) {
            sparse_frame(frame, events, history, totals, weight_sum, weight_variance, partials,
                         frame_dots, frame_scores, neurons, width, templates, tick % width, window >= 0);
        } else {
            tm_cpu_frame(frame, weights, active, history, totals, weight_sum, weight_variance, partials,
                         frame_dots, frame_scores, neurons, width, templates, tick % width, window >= 0, 1);
        }
        if (window >= 0) {
            std::copy_n(frame_dots, templates, dots + window * templates);
            std::copy_n(frame_scores, templates, scores + window * templates);
        }
    });
}

template <typename Storage>
void tail_replay_pair(const int* binned, const int* weights, const long long* weight_sum,
                      const long long* weight_variance, int* dots, float* scores, std::int64_t* times,
                      int frames, int neurons, int width, int templates, std::int64_t interval_ns,
                      std::int64_t spin_ns) {
    const int first_count = (templates + 1) / 2;
    const int second_count = templates - first_count;
    const auto first_events = pack_template_events<Storage>(weights, neurons, width, first_count);
    const auto second_events = pack_template_events<Storage>(weights + first_count * neurons * width,
                                                            neurons, width, second_count);
    alignas(64) std::atomic<int> command{0};
    alignas(64) std::atomic<int> complete{0};
#pragma omp parallel num_threads(2)
    {
        const bool worker = omp_get_thread_num() == 1;
        const int count = worker ? second_count : first_count;
        const int offset = worker ? first_count : 0;
        const auto& events = worker ? second_events : first_events;
        std::vector<long long> history(2 * width);
        long long totals[2]{};
        std::vector<Storage> partials(width * count);
        std::vector<int> tick_dots(count);
        std::vector<float> tick_scores(count);
        const auto update = [&](int tick, int window) {
            sparse_frame(binned + tick * neurons, events, history.data(), totals, weight_sum + offset,
                         weight_variance + offset, partials.data(), tick_dots.data(), tick_scores.data(),
                         neurons, width, count, tick % width, window >= 0);
            if (window >= 0) {
                std::copy_n(tick_dots.data(), count, dots + window * templates + offset);
                std::copy_n(tick_scores.data(), count, scores + window * templates + offset);
            }
        };
#pragma omp barrier
        if (worker) {
            for (int tick = 0; tick < frames; ++tick) {
                while (command.load(std::memory_order_acquire) < tick + 1) {
                    pause_cpu();
                }
                update(tick, tick - width + 1);
                complete.store(tick + 1, std::memory_order_release);
            }
        } else {
            const bool paired = omp_get_num_threads() == 2;
            // If the OpenMP runtime supplies only one worker, use the ordinary single-thread replay.
            if (paired) {
                replay_timed_frames(frames, width, interval_ns, spin_ns, times, [&](int tick, int window) {
                    command.store(tick + 1, std::memory_order_release);
                    update(tick, window);
                    while (complete.load(std::memory_order_acquire) < tick + 1) {
                        pause_cpu();
                    }
                });
            } else {
                std::vector<long long> all_history(2 * width);
                long long all_totals[2]{};
                std::vector<Storage> all_partials(width * templates);
                std::vector<int> frame_dots(templates);
                std::vector<float> frame_scores(templates);
                tail_replay<Storage, true>(binned, weights, nullptr, all_history.data(), all_totals,
                    weight_sum, weight_variance, all_partials.data(), frame_dots.data(), frame_scores.data(),
                    dots, scores, times, frames, neurons, width, templates, interval_ns, spin_ns);
            }
        }
    }
}

}  // namespace

extern "C" void tm_cpu_tail_replay(const int* binned, const int* weights, int* active,
                                   long long* history, long long* totals, const long long* weight_sum,
                                   const long long* weight_variance, int* partials,
                                   int* frame_dots, float* frame_scores, int* dots, float* scores,
                                   std::int64_t* times, int frames, int neurons, int width, int templates,
                                   std::int64_t interval_ns, std::int64_t spin_ns, int mode) {
    if (mode == 4) {
        tail_replay_pair<int>(binned, weights, weight_sum, weight_variance, dots, scores, times,
                             frames, neurons, width, templates, interval_ns, spin_ns);
    } else if (mode == 3) {
        tail_replay_pair<std::uint16_t>(binned, weights, weight_sum, weight_variance, dots, scores, times,
                                       frames, neurons, width, templates, interval_ns, spin_ns);
    } else if (mode == 2) {
        std::vector<std::uint16_t> compact_partials(width * templates);
        tail_replay<std::uint16_t, true>(binned, weights, active, history, totals, weight_sum, weight_variance,
            compact_partials.data(), frame_dots, frame_scores, dots, scores, times, frames, neurons, width,
            templates, interval_ns, spin_ns);
    } else if (mode == 1) {
        tail_replay<int, true>(binned, weights, active, history, totals, weight_sum, weight_variance, partials,
            frame_dots, frame_scores, dots, scores, times, frames, neurons, width, templates, interval_ns, spin_ns);
    } else {
        tail_replay<int, false>(binned, weights, active, history, totals, weight_sum, weight_variance, partials,
            frame_dots, frame_scores, dots, scores, times, frames, neurons, width, templates, interval_ns, spin_ns);
    }
}
