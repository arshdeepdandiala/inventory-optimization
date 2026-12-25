// Batch entry points: many items, run in parallel. Arrays are row-major, items first.
//
// Demand comes from a "source" with one method, row(item, buffer): a stored matrix (no copy), or
// draws from the portable Rng (one stream per item, generated inside the worker thread so sampling
// runs in parallel too and the full item x day matrix never exists). Every policy an item is
// scored on sees the same demand path: common random numbers, so differences between policies are
// not sampling noise, and the fill-rate bisection compares like with like.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "iopt/parallel.hpp"
#include "iopt/rng.hpp"
#include "iopt/sim.hpp"

namespace iopt {

struct MatrixDemand {
    const double* data;
    std::size_t n_days;

    [[nodiscard]] std::size_t days() const { return n_days; }
    std::span<const double> row(std::size_t item, std::vector<double>& /*buffer*/) const {
        return {data + item * n_days, n_days};
    }
};

// Daily count demand: Poisson, or negative binomial when var > mean (see Rng::count).
struct SampledDemand {
    const double* mean;  // per item, units per day
    const double* var;   // per item, variance per day
    std::size_t n_days;
    std::uint64_t seed;

    [[nodiscard]] std::size_t days() const { return n_days; }
    std::span<const double> row(std::size_t item, std::vector<double>& buffer) const {
        buffer.resize(n_days);
        Rng rng(seed, item);
        for (auto& x : buffer) x = rng.count(mean[item], var[item]);
        return buffer;
    }
};

// Policies simulated side by side per item (see simulate_block). Measured on x86 with 64 policies
// per item: 1 lane 130 ms, 4 lanes 71, 8 lanes 74, 16 lanes 56, 32 lanes 64 (docs/cpp-core.md).
inline constexpr std::size_t kLanes = 16;

inline void check(const Params& p) {
    if (p.review < 1) throw std::invalid_argument("review must be at least 1 day");
    if (p.lead < 0) throw std::invalid_argument("lead must be 0 or more days");
}

// Score n_cand (s, S) policies per item. s and S are (n_items, n_cand); out is (n_items, n_cand).
template <class Source>
void evaluate_grid(const Source& src, std::size_t n_items, const double* s, const double* S, std::size_t n_cand,
                   const Params& p, Stats* out, unsigned threads) {
    check(p);
    parallel_for(n_items, threads, [&](std::size_t i) {
        std::vector<double> buffer, ring;
        const auto d = src.row(i, buffer);
        const std::size_t row = i * n_cand;
        std::size_t c = 0;
        for (; c + kLanes <= n_cand; c += kLanes)
            simulate_block<kLanes>(d, s + row + c, S + row + c, p, out + row + c, ring);
        if (c < n_cand) {  // last partial block: pad with copies of the last policy
            std::array<double, kLanes> ps{}, pS{};
            std::array<Stats, kLanes> po{};
            for (std::size_t k = 0; k < kLanes; ++k) {
                const std::size_t src_c = std::min(c + k, n_cand - 1);
                ps[k] = s[row + src_c];
                pS[k] = S[row + src_c];
            }
            simulate_block<kLanes>(d, ps.data(), pS.data(), p, po.data(), ring);
            std::copy_n(po.begin(), n_cand - c, out + row + c);
        }
    });
}

// Smallest whole S in [0, s_hi[i]] whose simulated (R, S) fill reaches target, by bisection.
// Fill rises with S on a fixed demand path, so bisection needs about log2(s_hi) simulations
// instead of s_hi. If even s_hi misses, the item gets s_hi. Writes S and its fill per item.
template <class Source>
void search_fill(const Source& src, std::size_t n_items, const double* s_hi, double target, const Params& p,
                 double* level_out, double* fill_out, unsigned threads) {
    check(p);
    parallel_for(n_items, threads, [&](std::size_t i) {
        std::vector<double> buffer;
        Pipeline pipe(p.lead);
        const auto d = src.row(i, buffer);
        auto fill_at = [&](double level) { return simulate_ss(d, level - 1.0, level, p, pipe).fill(); };
        double lo = 0.0;
        double hi = s_hi[i];
        double fill_hi = fill_at(hi);
        if (fill_hi >= target) {
            while (lo < hi) {
                const double mid = std::floor((lo + hi) / 2.0);
                const double f = fill_at(mid);
                if (f >= target) {
                    hi = mid;
                    fill_hi = f;
                } else {
                    lo = mid + 1.0;
                }
            }
        }
        level_out[i] = hi;
        fill_out[i] = fill_hi;
    });
}

// Daily trace for every item. levels is (n_items, n_reviews); outputs are (n_items, n_days).
inline void replay_periodic(const double* demand, std::size_t n_items, std::size_t n_days, const double* levels,
                            std::size_t n_reviews, const Params& p, double* sold, double* lost, double* on_hand,
                            unsigned threads) {
    check(p);
    parallel_for(n_items, threads, [&](std::size_t i) {
        const std::size_t row = i * n_days;
        replay_periodic({demand + row, n_days}, {levels + i * n_reviews, n_reviews}, p, sold + row, lost + row,
                        on_hand + row);
    });
}

// Draw the sampled demand into out (n_items, n_days), for inspection or to feed another backend.
inline void sample(const SampledDemand& src, std::size_t n_items, double* out, unsigned threads) {
    parallel_for(n_items, threads, [&](std::size_t i) {
        std::vector<double> buffer;
        const auto d = src.row(i, buffer);
        std::copy(d.begin(), d.end(), out + i * src.n_days);
    });
}

}  // namespace iopt
