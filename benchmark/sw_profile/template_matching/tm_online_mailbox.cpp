#include <chrono>
#include <cstdint>

// One CPU producer and one acknowledgement slot per resident CUDA block.
extern "C" int tm_online_exchange(std::uint32_t* command, const std::uint32_t* completed,
                                  int blocks, std::uint32_t ticket, std::int64_t timeout_ns) {
    using Clock = std::chrono::steady_clock;
    const auto expires = Clock::now() + std::chrono::nanoseconds(timeout_ns);
    __atomic_store_n(command, ticket, __ATOMIC_RELEASE);
    for (int block = 0; block < blocks; ++block) {
        unsigned int polls = 0;
        while (__atomic_load_n(completed + block, __ATOMIC_ACQUIRE) != ticket) {
            if (++polls % 128 == 0 && Clock::now() >= expires) {
                return 0;
            }
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
    return 1;
}

extern "C" void tm_online_stop(std::uint32_t* command) {
    __atomic_store_n(command, UINT32_MAX, __ATOMIC_RELEASE);
}
