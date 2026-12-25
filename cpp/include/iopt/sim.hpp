// Day-by-day simulation of one site under periodic review with lost sales.
//
// The timing matches inventory_optimization.simulate.simulate_periodic exactly (IOMS ch. 5.3):
//   1. the order due today arrives,
//   2. customers buy from the shelf; demand the shelf cannot meet is lost,
//   3. on review days (t = 0, R, 2R, ...) the site checks its inventory position IP = on hand +
//      on order; under (s, S) it orders S - IP when IP <= s. The order is on the shelf at the start
//      of day t + L + 1.
// An (R, S) policy is (s, S) with s = S - 1, since demand and levels are whole units.
//
// Speed comes from three things NumPy's version cannot do: on-order stock is a running total
// instead of a sum over the arrival array, arrivals sit in a ring buffer of L + 1 slots that stays
// in L1 cache, and every day of one item runs in registers without temporary arrays.
#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace iopt {

struct Params {
    int review = 7;  // R, days between reviews
    int lead = 3;    // L, an order placed at the end of day t is on the shelf on day t + L + 1
    int warmup = 0;  // days left out of the statistics
};

// Sums over the days from warmup on.
struct Stats {
    double sold = 0.0;
    double lost = 0.0;
    double on_hand = 0.0;  // end-of-day units, summed over days (divide by days for the average)
    double orders = 0.0;   // orders placed

    [[nodiscard]] double fill() const {
        const double demand = sold + lost;
        return demand > 0.0 ? sold / demand : 1.0;
    }
};

// Ring of L + 1 arrival slots: the slot read on day t is the one an order placed on day t fills,
// because that order arrives on day t + L + 1, which maps to the same slot.
class Pipeline {
public:
    explicit Pipeline(int lead) : slots_(static_cast<std::size_t>(lead) + 1, 0.0) {}

    void reset() {
        std::fill(slots_.begin(), slots_.end(), 0.0);
        pos_ = 0;
    }
    double take() {
        const double x = slots_[pos_];
        slots_[pos_] = 0.0;
        return x;
    }
    void place(double q) { slots_[pos_] += q; }
    void advance() { pos_ = (pos_ + 1 == slots_.size()) ? 0 : pos_ + 1; }

private:
    std::vector<double> slots_;
    std::size_t pos_ = 0;
};

// One item under one (s, S) policy. The shelf starts full at S with nothing on order.
inline Stats simulate_ss(std::span<const double> demand, double s, double S, const Params& p, Pipeline& pipe) {
    pipe.reset();
    Stats st;
    double on_hand = S;
    double on_order = 0.0;
    int to_review = 0;
    const std::size_t warmup = static_cast<std::size_t>(std::max(p.warmup, 0));
    for (std::size_t t = 0; t < demand.size(); ++t) {
        const double arriving = pipe.take();
        on_hand += arriving;
        on_order -= arriving;
        const double d = demand[t];
        const double sold = std::min(on_hand, d);
        on_hand -= sold;
        const bool counted = t >= warmup;
        if (counted) {
            st.sold += sold;
            st.lost += d - sold;
            st.on_hand += on_hand;
        }
        if (to_review == 0) {
            to_review = p.review;
            const double position = on_hand + on_order;
            if (position <= s) {
                const double q = S - position;
                if (q > 0.0) {
                    pipe.place(q);
                    on_order += q;
                    if (counted) st.orders += 1.0;
                }
            }
        }
        --to_review;
        pipe.advance();
    }
    return st;
}

// K policies of one item side by side on the same demand path (structure of arrays).
//
// The one-policy loop is latency bound: each day waits for the previous day's on-hand. With K
// independent policies in lanes, the compiler turns the lane loops into SIMD instructions and the
// CPU overlaps the K dependency chains. The arithmetic per lane is exactly simulate_ss's, so the
// results are identical; only the speed changes (measured in docs/cpp-core.md).
template <std::size_t K>
void simulate_block(std::span<const double> demand, const double* s, const double* S, const Params& p, Stats* out,
                    std::vector<double>& ring) {
    const std::size_t slots = static_cast<std::size_t>(p.lead) + 1;
    ring.assign(slots * K, 0.0);
    alignas(64) double on_hand[K], on_order[K], sold_sum[K], lost_sum[K], held[K], orders[K];
    for (std::size_t k = 0; k < K; ++k) {
        on_hand[k] = S[k];
        on_order[k] = sold_sum[k] = lost_sum[k] = held[k] = orders[k] = 0.0;
    }
    const std::size_t warmup = std::min(static_cast<std::size_t>(std::max(p.warmup, 0)), demand.size());
    std::size_t pos = 0;
    int to_review = 0;
    // One day for all lanes. counted is a template argument so the lane loops have no branch
    // inside and vectorise; warm-up days and counted days run as two separate loops.
    auto day = [&]<bool counted>(std::size_t t) {
        double* slot = ring.data() + pos * K;
        const double d = demand[t];
        for (std::size_t k = 0; k < K; ++k) {
            on_hand[k] += slot[k];
            on_order[k] -= slot[k];
            slot[k] = 0.0;
            const double sold = d < on_hand[k] ? d : on_hand[k];  // std::min(on_hand, d)
            on_hand[k] -= sold;
            if constexpr (counted) {
                sold_sum[k] += sold;
                lost_sum[k] += d - sold;
                held[k] += on_hand[k];
            }
        }
        if (to_review == 0) {
            to_review = p.review;
            for (std::size_t k = 0; k < K; ++k) {
                const double position = on_hand[k] + on_order[k];
                double q = position <= s[k] ? S[k] - position : 0.0;
                q = q > 0.0 ? q : 0.0;
                slot[k] += q;
                on_order[k] += q;
                if constexpr (counted) orders[k] += q > 0.0 ? 1.0 : 0.0;
            }
        }
        --to_review;
        pos = (pos + 1 == slots) ? 0 : pos + 1;
    };
    for (std::size_t t = 0; t < warmup; ++t) day.template operator()<false>(t);
    for (std::size_t t = warmup; t < demand.size(); ++t) day.template operator()<true>(t);
    for (std::size_t k = 0; k < K; ++k) out[k] = {sold_sum[k], lost_sum[k], held[k], orders[k]};
}

// Full daily trace of one item with a level per review, exactly as simulate_periodic computes it.
// levels[k] applies at review k; after the last level the site stops ordering.
inline void replay_periodic(std::span<const double> demand, std::span<const double> levels, const Params& p,
                            double* sold, double* lost, double* on_hand_out) {
    Pipeline pipe(p.lead);
    double on_hand = levels.empty() ? 0.0 : levels[0];
    double on_order = 0.0;
    const auto review = static_cast<std::size_t>(p.review);
    for (std::size_t t = 0; t < demand.size(); ++t) {
        const double arriving = pipe.take();
        on_hand += arriving;
        on_order -= arriving;
        sold[t] = std::min(on_hand, demand[t]);
        lost[t] = demand[t] - sold[t];
        on_hand -= sold[t];
        const std::size_t k = t / review;
        if (t % review == 0 && k < levels.size()) {
            const double q = std::max(levels[k] - on_hand - on_order, 0.0);
            pipe.place(q);
            on_order += q;
        }
        on_hand_out[t] = on_hand;
        pipe.advance();
    }
}

}  // namespace iopt
