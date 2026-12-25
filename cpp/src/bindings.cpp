// Python bindings for the engine. Module name: iopt_core.
//
// Inputs arrive as C-contiguous float64 NumPy arrays (pybind11 converts anything else once, up
// front). The GIL is released while the engine runs, so the worker threads never touch Python
// objects and other Python threads keep running. Outputs are new NumPy arrays.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "iopt/engine.hpp"

namespace py = pybind11;

namespace {

using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

iopt::Params params(int review, int lead, int warmup) {
    return {review, lead, warmup};
}

std::size_t dim(const Array& a, py::ssize_t axis) {
    return static_cast<std::size_t>(a.shape(axis));
}

void require(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

void check_rows(const Array& mean, const Array& var) {
    require(mean.ndim() == 1 && var.ndim() == 1 && mean.shape(0) == var.shape(0),
            "mean and var must be 1-D arrays of the same length");
}

// Copy engine stats into four (n_items, n_cand) arrays.
py::tuple stats_to_numpy(const std::vector<iopt::Stats>& st, std::size_t n_items, std::size_t n_cand) {
    const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(n_items), static_cast<py::ssize_t>(n_cand)};
    Array sold(shape), lost(shape), on_hand(shape), orders(shape);
    auto* ps = sold.mutable_data();
    auto* pl = lost.mutable_data();
    auto* ph = on_hand.mutable_data();
    auto* po = orders.mutable_data();
    for (std::size_t k = 0; k < st.size(); ++k) {
        ps[k] = st[k].sold;
        pl[k] = st[k].lost;
        ph[k] = st[k].on_hand;
        po[k] = st[k].orders;
    }
    return py::make_tuple(sold, lost, on_hand, orders);
}

template <class Source>
py::tuple evaluate(const Source& src, std::size_t n_items, const Array& s, const Array& S, int review, int lead,
                   int warmup, unsigned threads) {
    require(s.ndim() == 2 && S.ndim() == 2 && s.shape(0) == S.shape(0) && s.shape(1) == S.shape(1),
            "s and S must be 2-D arrays of the same shape (n_items, n_candidates)");
    require(dim(s, 0) == n_items, "s and S need one row per item");
    const std::size_t n_cand = dim(s, 1);
    std::vector<iopt::Stats> out(n_items * n_cand);
    {
        py::gil_scoped_release release;
        iopt::evaluate_grid(src, n_items, s.data(), S.data(), n_cand, params(review, lead, warmup), out.data(),
                            threads);
    }
    return stats_to_numpy(out, n_items, n_cand);
}

template <class Source>
py::tuple search(const Source& src, std::size_t n_items, const Array& s_hi, double target, int review, int lead,
                 int warmup, unsigned threads) {
    require(s_hi.ndim() == 1 && dim(s_hi, 0) == n_items, "s_hi needs one value per item");
    Array level(static_cast<py::ssize_t>(n_items)), fill(static_cast<py::ssize_t>(n_items));
    double* pl = level.mutable_data();
    double* pf = fill.mutable_data();
    {
        py::gil_scoped_release release;
        iopt::search_fill(src, n_items, s_hi.data(), target, params(review, lead, warmup), pl, pf, threads);
    }
    return py::make_tuple(level, fill);
}

}  // namespace

PYBIND11_MODULE(iopt_core, m) {
    m.doc() = "C++20 Monte Carlo core for inventory_optimization (use inventory_optimization.fastsim)";
    m.attr("__version__") = IOPT_VERSION;
    m.def("hardware_threads", [] { return iopt::resolve_threads(0); });

    m.def(
        "evaluate_matrix",
        [](const Array& demand, const Array& s, const Array& S, int review, int lead, int warmup, unsigned threads) {
            require(demand.ndim() == 2, "demand must be (n_items, n_days)");
            const iopt::MatrixDemand src{demand.data(), dim(demand, 1)};
            return evaluate(src, dim(demand, 0), s, S, review, lead, warmup, threads);
        },
        py::arg("demand"), py::arg("s"), py::arg("S"), py::arg("review"), py::arg("lead"), py::arg("warmup"),
        py::arg("threads"));

    m.def(
        "evaluate_sampled",
        [](const Array& mean, const Array& var, std::size_t days, std::uint64_t seed, const Array& s, const Array& S,
           int review, int lead, int warmup, unsigned threads) {
            check_rows(mean, var);
            const iopt::SampledDemand src{mean.data(), var.data(), days, seed};
            return evaluate(src, dim(mean, 0), s, S, review, lead, warmup, threads);
        },
        py::arg("mean"), py::arg("var"), py::arg("days"), py::arg("seed"), py::arg("s"), py::arg("S"),
        py::arg("review"), py::arg("lead"), py::arg("warmup"), py::arg("threads"));

    m.def(
        "search_fill_matrix",
        [](const Array& demand, const Array& s_hi, double target, int review, int lead, int warmup, unsigned threads) {
            require(demand.ndim() == 2, "demand must be (n_items, n_days)");
            const iopt::MatrixDemand src{demand.data(), dim(demand, 1)};
            return search(src, dim(demand, 0), s_hi, target, review, lead, warmup, threads);
        },
        py::arg("demand"), py::arg("s_hi"), py::arg("target"), py::arg("review"), py::arg("lead"), py::arg("warmup"),
        py::arg("threads"));

    m.def(
        "search_fill_sampled",
        [](const Array& mean, const Array& var, std::size_t days, std::uint64_t seed, const Array& s_hi, double target,
           int review, int lead, int warmup, unsigned threads) {
            check_rows(mean, var);
            const iopt::SampledDemand src{mean.data(), var.data(), days, seed};
            return search(src, dim(mean, 0), s_hi, target, review, lead, warmup, threads);
        },
        py::arg("mean"), py::arg("var"), py::arg("days"), py::arg("seed"), py::arg("s_hi"), py::arg("target"),
        py::arg("review"), py::arg("lead"), py::arg("warmup"), py::arg("threads"));

    m.def(
        "replay_periodic",
        [](const Array& demand, const Array& levels, int review, int lead, unsigned threads) {
            require(demand.ndim() == 2 && levels.ndim() == 2 && demand.shape(0) == levels.shape(0),
                    "demand is (n_items, n_days) and levels (n_items, n_reviews)");
            const std::size_t n_items = dim(demand, 0), n_days = dim(demand, 1);
            Array sold(demand.request().shape), lost(demand.request().shape), on_hand(demand.request().shape);
            double* ps = sold.mutable_data();
            double* pl = lost.mutable_data();
            double* ph = on_hand.mutable_data();
            {
                py::gil_scoped_release release;
                iopt::replay_periodic(demand.data(), n_items, n_days, levels.data(), dim(levels, 1),
                                      params(review, lead, 0), ps, pl, ph, threads);
            }
            return py::make_tuple(sold, lost, on_hand);
        },
        py::arg("demand"), py::arg("levels"), py::arg("review"), py::arg("lead"), py::arg("threads"));

    m.def(
        "sample_demand",
        [](const Array& mean, const Array& var, std::size_t days, std::uint64_t seed, unsigned threads) {
            check_rows(mean, var);
            const std::size_t n_items = dim(mean, 0);
            Array out({static_cast<py::ssize_t>(n_items), static_cast<py::ssize_t>(days)});
            double* po = out.mutable_data();
            {
                py::gil_scoped_release release;
                iopt::sample({mean.data(), var.data(), days, seed}, n_items, po, threads);
            }
            return out;
        },
        py::arg("mean"), py::arg("var"), py::arg("days"), py::arg("seed"), py::arg("threads"));
}
