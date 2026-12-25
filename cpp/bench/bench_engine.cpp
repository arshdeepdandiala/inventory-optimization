// Micro-benchmarks: cost per simulated day, per demand draw, and thread scaling of a grid search.
// Build with -DIOPT_BUILD_BENCH=ON, run build/iopt_bench. Items/s below are item-days per second.
#include <benchmark/benchmark.h>

#include <cmath>
#include <vector>

#include "iopt/engine.hpp"

namespace {

std::vector<double> demand_path(std::size_t days, double mean, double var) {
    iopt::Rng rng(7, 0);
    std::vector<double> d(days);
    for (auto& x : d) x = rng.count(mean, var);
    return d;
}

void BM_SimulateOnePolicy(benchmark::State& state) {
    const auto d = demand_path(2100, 2.0, 6.0);
    iopt::Pipeline pipe(3);
    for (auto _ : state) benchmark::DoNotOptimize(iopt::simulate_ss(d, 18.0, 30.0, {7, 3, 28}, pipe));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(d.size()));
}
BENCHMARK(BM_SimulateOnePolicy);

void BM_SampleCountDemand(benchmark::State& state) {
    const double mean = static_cast<double>(state.range(0)) / 10.0;
    iopt::Rng rng(1, 0);
    for (auto _ : state) benchmark::DoNotOptimize(rng.count(mean, 3.0 * mean));
    state.SetItemsProcessed(state.iterations());
}
BENCHMARK(BM_SampleCountDemand)->Arg(5)->Arg(20)->Arg(200);  // 0.5, 2 and 20 units a day

void BM_GridSearchThreads(benchmark::State& state) {
    const std::size_t n_items = 256, n_cand = 64, days = 2100;
    std::vector<double> mean(n_items), var(n_items), s(n_items * n_cand), S(n_items * n_cand);
    for (std::size_t i = 0; i < n_items; ++i) {
        mean[i] = 0.1 + 0.05 * static_cast<double>(i);
        var[i] = 3.0 * mean[i];
        for (std::size_t c = 0; c < n_cand; ++c) {
            S[i * n_cand + c] = std::ceil(mean[i] * 10.0 + static_cast<double>(c % 16) * 0.25 * std::sqrt(var[i] * 10));
            s[i * n_cand + c] = S[i * n_cand + c] - 1.0 - std::round(static_cast<double>(c / 16) * mean[i] * 7.0);
        }
    }
    const iopt::SampledDemand src{mean.data(), var.data(), days, 1};
    std::vector<iopt::Stats> out(n_items * n_cand);
    for (auto _ : state)
        iopt::evaluate_grid(src, n_items, s.data(), S.data(), n_cand, {7, 3, 28}, out.data(),
                            static_cast<unsigned>(state.range(0)));
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n_items * n_cand * days));
}
BENCHMARK(BM_GridSearchThreads)->Arg(1)->Arg(2)->Arg(4)->Arg(8)->UseRealTime()->Unit(benchmark::kMillisecond);

}  // namespace
