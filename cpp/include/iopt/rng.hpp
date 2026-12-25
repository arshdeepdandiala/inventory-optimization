// Portable random numbers for the Monte Carlo core.
//
// Why not <random>? The engines (std::mt19937_64) are specified exactly, but the distributions
// (std::gamma_distribution, std::poisson_distribution) are not: libstdc++ on Linux and libc++ on a
// Mac return different numbers from the same seed. A simulation study must give the same answer on
// the reviewer's laptop and in CI, so the generator and the three samplers are written out here.
//
// - Xoshiro256** (Blackman and Vigna, 2018): fast, 256 bits of state, passes BigCrush.
// - SplitMix64 turns (seed, stream) into a well-mixed starting state, so item i always gets the
//   same stream however many threads run and in whatever order they pick items up.
// - Gamma by Marsaglia and Tsang (2000); Poisson by multiplication for small means and by PTRS
//   (Hoermann, 1993) for larger ones. NumPy uses the same two Poisson methods.
//
// What is still not bit-identical across platforms: std::log/std::exp may differ in the last bit
// between C libraries, which can very rarely flip one integer draw.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace iopt {

inline std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

class Rng {
public:
    // One independent stream per (seed, stream) pair; stream is the item index.
    Rng(std::uint64_t seed, std::uint64_t stream) {
        std::uint64_t x = seed ^ (0xD1B54A32D192ED03ULL * (stream + 1));
        for (auto& w : s_) w = splitmix64(x);
    }

    std::uint64_t next() {
        const std::uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform on [0, 1) with 53 random bits.
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

    // Standard normal, Marsaglia polar method (both values used).
    double normal() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        double u = 0.0, v = 0.0, r2 = 0.0;
        do {
            u = 2.0 * uniform() - 1.0;
            v = 2.0 * uniform() - 1.0;
            r2 = u * u + v * v;
        } while (r2 >= 1.0 || r2 == 0.0);
        const double f = std::sqrt(-2.0 * std::log(r2) / r2);
        spare_ = v * f;
        has_spare_ = true;
        return u * f;
    }

    // Gamma(shape, scale), mean shape * scale.
    double gamma(double shape, double scale) {
        if (shape <= 0.0 || scale <= 0.0) return 0.0;
        if (shape < 1.0) {
            // Boost: Gamma(a) = Gamma(a + 1) * U^(1/a).
            const double u = uniform();
            return gamma(shape + 1.0, scale) * std::pow(u, 1.0 / shape);
        }
        const double d = shape - 1.0 / 3.0;
        const double c = 1.0 / std::sqrt(9.0 * d);
        for (;;) {
            double x = 0.0, v = 0.0;
            do {
                x = normal();
                v = 1.0 + c * x;
            } while (v <= 0.0);
            v = v * v * v;
            const double u = uniform();
            if (u < 1.0 - 0.0331 * x * x * x * x) return d * v * scale;
            if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v * scale;
        }
    }

    // Poisson(lambda) as a double, so it drops straight into the simulation.
    double poisson(double lambda) {
        if (lambda <= 0.0) return 0.0;
        if (lambda < 10.0) {
            // Multiply uniforms until the product drops below exp(-lambda): O(lambda) work.
            const double limit = std::exp(-lambda);
            double prod = uniform();
            double k = 0.0;
            while (prod > limit) {
                prod *= uniform();
                k += 1.0;
            }
            return k;
        }
        return poisson_ptrs(lambda);
    }

    // Count demand with the given mean and variance: Poisson, or negative binomial (a gamma-Poisson
    // mixture) when the variance is above the mean. Same rule as simopt.sample_daily_demand.
    double count(double mean, double var) {
        if (mean <= 0.0) return 0.0;
        const double extra = var - mean;
        if (extra > 1e-9) return poisson(gamma(mean * mean / extra, extra / mean));
        return poisson(mean);
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    // log(k!) without std::lgamma, which writes the global signgam on some C libraries and so is
    // not safe to call from several threads.
    static double log_factorial(double k) {
        static const std::array<double, 256> table = [] {
            std::array<double, 256> t{};
            for (std::size_t i = 1; i < t.size(); ++i) t[i] = t[i - 1] + std::log(static_cast<double>(i));
            return t;
        }();
        if (k < 256.0) return table[static_cast<std::size_t>(k)];
        const double x = k + 1.0;  // Stirling series for log Gamma(x), error below 1e-15 here
        const double x2 = x * x;
        return (x - 0.5) * std::log(x) - x + 0.5 * std::log(2.0 * std::numbers::pi) + 1.0 / (12.0 * x) -
               1.0 / (360.0 * x * x2) + 1.0 / (1260.0 * x * x2 * x2);
    }

    double poisson_ptrs(double lambda) {
        const double slam = std::sqrt(lambda);
        const double loglam = std::log(lambda);
        const double b = 0.931 + 2.53 * slam;
        const double a = -0.059 + 0.02483 * b;
        const double invalpha = 1.1239 + 1.1328 / (b - 3.4);
        const double vr = 0.9277 - 3.6224 / (b - 2.0);
        for (;;) {
            const double u = uniform() - 0.5;
            const double v = uniform();
            const double us = 0.5 - std::abs(u);
            const double k = std::floor((2.0 * a / us + b) * u + lambda + 0.43);
            if (us >= 0.07 && v <= vr) return k;
            if (k < 0.0 || (us < 0.013 && v > us)) continue;
            if (std::log(v) + std::log(invalpha) - std::log(a / (us * us) + b) <=
                -lambda + k * loglam - log_factorial(k))
                return k;
        }
    }

    std::array<std::uint64_t, 4> s_{};
    double spare_ = 0.0;
    bool has_spare_ = false;
};

}  // namespace iopt
