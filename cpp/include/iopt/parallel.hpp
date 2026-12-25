// A minimal parallel for-loop over independent items, on std::thread.
//
// Why not OpenMP? Apple's clang ships without it, and the package must build on a Mac with only the
// Xcode command-line tools. Why not std::execution::par? libc++ does not implement it yet.
//
// Items are handed out one at a time from an atomic counter (dynamic scheduling). Items cost
// different amounts (sampling a fast mover takes longer, bisection takes a different number of
// steps), so a static split would leave threads idle at the end. Each item writes only its own
// output slots, so no locks are needed in the hot path.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace iopt {

// 0 means one thread per hardware thread.
inline unsigned resolve_threads(unsigned threads) {
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    return threads;
}

template <class F>
void parallel_for(std::size_t n, unsigned threads, F&& body) {
    threads = static_cast<unsigned>(std::min<std::size_t>(resolve_threads(threads), n));
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) body(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&] {
        for (;;) {
            const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            try {
                body(i);
            } catch (...) {
                const std::lock_guard lock(error_mutex);
                if (!error) error = std::current_exception();
                next.store(n, std::memory_order_relaxed);  // stop handing out work
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (unsigned k = 1; k < threads; ++k) pool.emplace_back(worker);
    worker();  // the calling thread works too
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace iopt
