#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "iopt/engine.hpp"

namespace {

// 12 items of different speeds, 300 days.
struct Instance {
    std::vector<double> mean, var;
    iopt::SampledDemand src() const { return {mean.data(), var.data(), 300, 2026}; }
};

Instance instance() {
    Instance in;
    for (int i = 0; i < 12; ++i) {
        in.mean.push_back(0.2 + 1.5 * i);
        in.var.push_back((0.2 + 1.5 * i) * (1.0 + 0.4 * i));
    }
    return in;
}

TEST(Engine, ResultsDoNotDependOnTheThreadCount) {
    const auto in = instance();
    const std::size_t n = in.mean.size(), c = 3;
    std::vector<double> s, S;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < c; ++k) {
            S.push_back(in.mean[i] * 10 + 3.0 * static_cast<double>(k));
            s.push_back(S.back() - 1.0 - static_cast<double>(k));
        }
    std::vector<iopt::Stats> one(n * c), many(n * c);
    iopt::evaluate_grid(in.src(), n, s.data(), S.data(), c, {7, 3, 28}, one.data(), 1);
    iopt::evaluate_grid(in.src(), n, s.data(), S.data(), c, {7, 3, 28}, many.data(), 4);
    for (std::size_t k = 0; k < n * c; ++k) {
        EXPECT_EQ(one[k].sold, many[k].sold);
        EXPECT_EQ(one[k].on_hand, many[k].on_hand);
        EXPECT_EQ(one[k].orders, many[k].orders);
    }
}

TEST(Engine, SampledAndStoredDemandGiveTheSameAnswer) {
    const auto in = instance();
    const std::size_t n = in.mean.size();
    std::vector<double> d(n * 300);
    iopt::sample(in.src(), n, d.data(), 3);
    std::vector<double> hi(n);
    for (std::size_t i = 0; i < n; ++i) hi[i] = std::ceil(in.mean[i] * 10 + 4 * std::sqrt(in.var[i] * 10));
    std::vector<double> lvl_a(n), fill_a(n), lvl_b(n), fill_b(n);
    iopt::search_fill(in.src(), n, hi.data(), 0.95, {7, 3, 28}, lvl_a.data(), fill_a.data(), 2);
    iopt::search_fill(iopt::MatrixDemand{d.data(), 300}, n, hi.data(), 0.95, {7, 3, 28}, lvl_b.data(), fill_b.data(),
                      2);
    EXPECT_EQ(lvl_a, lvl_b);
    EXPECT_EQ(fill_a, fill_b);
}

TEST(Engine, BisectionFindsTheSameLevelAsALinearScan) {
    const auto in = instance();
    const std::size_t n = in.mean.size();
    std::vector<double> d(n * 300);
    iopt::sample(in.src(), n, d.data(), 1);
    for (const double target : {0.8, 0.9, 0.95, 0.99}) {
        std::vector<double> hi(n, 80.0), lvl(n), fill(n);
        iopt::search_fill(iopt::MatrixDemand{d.data(), 300}, n, hi.data(), target, {7, 3, 28}, lvl.data(), fill.data(),
                          0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::span<const double> row(d.data() + i * 300, 300);
            iopt::Pipeline pipe(3);
            double first = 80.0;
            for (double level = 0.0; level <= 80.0; level += 1.0) {
                if (iopt::simulate_ss(row, level - 1.0, level, {7, 3, 28}, pipe).fill() >= target) {
                    first = level;
                    break;
                }
            }
            EXPECT_EQ(lvl[i], first) << "item " << i << " target " << target;
            EXPECT_TRUE(fill[i] >= target || lvl[i] == 80.0);
        }
    }
}

TEST(Engine, BadParametersAndWorkerExceptionsReachTheCaller) {
    const auto in = instance();
    std::vector<double> hi(12, 10.0), lvl(12), fill(12);
    EXPECT_THROW(iopt::search_fill(in.src(), 12, hi.data(), 0.9, {0, 3, 0}, lvl.data(), fill.data(), 2),
                 std::invalid_argument);
    EXPECT_THROW(iopt::parallel_for(100, 4,
                                    [](std::size_t i) {
                                        if (i == 57) throw std::runtime_error("boom");
                                    }),
                 std::runtime_error);
}

}  // namespace
