#include <gtest/gtest.h>

#include <vector>

#include "iopt/sim.hpp"

namespace {

using iopt::Params;
using iopt::Pipeline;
using iopt::simulate_ss;

TEST(Sim, ExactLevelOnConstantDemandNeverRunsOut) {
    // 2 units a day, R = 7, L = 3: S = 2 * (7 + 3) covers each cycle exactly.
    const std::vector<double> d(70, 2.0);
    Pipeline pipe(3);
    const auto st = simulate_ss(d, 19.0, 20.0, {7, 3, 14}, pipe);
    EXPECT_DOUBLE_EQ(st.lost, 0.0);
    EXPECT_DOUBLE_EQ(st.fill(), 1.0);
    EXPECT_DOUBLE_EQ(st.sold, 2.0 * 56);
    EXPECT_DOUBLE_EQ(st.orders, 8.0);  // reviews on days 14, 21, ..., 63
}

TEST(Sim, OneUnitShortLosesAtMostOneUnitPerCycle) {
    const std::vector<double> d(70, 2.0);
    Pipeline pipe(3);
    const auto st = simulate_ss(d, 18.0, 19.0, {7, 3, 14}, pipe);
    EXPECT_GT(st.lost, 0.0);
    EXPECT_LE(st.lost, 8.0);
}

TEST(Sim, OrderArrivesLeadPlusOneDaysAfterReview) {
    std::vector<double> d(21, 0.0);
    d[0] = 5.0;  // shelf empties on day 0, the order placed that evening lands on day 4
    std::vector<double> sold(21), lost(21), on_hand(21);
    const std::vector<double> levels(3, 5.0);
    iopt::replay_periodic(d, levels, {7, 3, 0}, sold.data(), lost.data(), on_hand.data());
    const std::vector<double> expected{0, 0, 0, 0, 5};
    for (std::size_t t = 0; t < expected.size(); ++t) EXPECT_DOUBLE_EQ(on_hand[t], expected[t]) << "day " << t;
}

TEST(Sim, ZeroLeadArrivesNextMorning) {
    std::vector<double> d{4, 0, 0};
    Pipeline pipe(0);
    const auto st = simulate_ss(d, 3.0, 4.0, {1, 0, 0}, pipe);
    EXPECT_DOUBLE_EQ(st.on_hand, 0.0 + 4.0 + 4.0);
}

TEST(Sim, LowerReorderPointOrdersLessOftenAndHoldsLess) {
    std::vector<double> d(400);
    for (std::size_t t = 0; t < d.size(); ++t) d[t] = static_cast<double>((t * 7) % 5);  // 0..4, mean 2
    Pipeline pipe(2);
    const auto rs = simulate_ss(d, 29.0, 30.0, {7, 2, 28}, pipe);
    const auto ss = simulate_ss(d, 15.0, 30.0, {7, 2, 28}, pipe);
    EXPECT_LT(ss.orders, rs.orders);
    EXPECT_LT(ss.on_hand, rs.on_hand);
}

TEST(Sim, ReplayWithConstantLevelsMatchesTheKernel) {
    std::vector<double> d(200);
    for (std::size_t t = 0; t < d.size(); ++t) d[t] = static_cast<double>((t * 13) % 7);
    const std::vector<double> levels(200 / 7 + 1, 25.0);
    std::vector<double> sold(200), lost(200), on_hand(200);
    iopt::replay_periodic(d, levels, {7, 3, 0}, sold.data(), lost.data(), on_hand.data());
    Pipeline pipe(3);
    const auto st = simulate_ss(d, 24.0, 25.0, {7, 3, 0}, pipe);
    double s = 0, l = 0, h = 0;
    for (std::size_t t = 0; t < d.size(); ++t) {
        s += sold[t];
        l += lost[t];
        h += on_hand[t];
    }
    EXPECT_DOUBLE_EQ(st.sold, s);
    EXPECT_DOUBLE_EQ(st.lost, l);
    EXPECT_DOUBLE_EQ(st.on_hand, h);
}

}  // namespace

namespace {

TEST(Sim, BlockOfPoliciesMatchesOnePolicyAtATime) {
    std::vector<double> d(500);
    for (std::size_t t = 0; t < d.size(); ++t) d[t] = static_cast<double>((t * 31) % 9) * 0.5;
    constexpr std::size_t K = 16;
    std::vector<double> s(K), S(K), ring;
    for (std::size_t k = 0; k < K; ++k) {
        S[k] = 10.0 + 2.0 * static_cast<double>(k);
        s[k] = S[k] - 1.0 - static_cast<double>(k % 5) * 3.0;
    }
    for (const int warmup : {0, 28, 600}) {
        const iopt::Params p{7, 3, warmup};
        std::vector<iopt::Stats> block(K);
        iopt::simulate_block<K>(d, s.data(), S.data(), p, block.data(), ring);
        iopt::Pipeline pipe(3);
        for (std::size_t k = 0; k < K; ++k) {
            const auto one = iopt::simulate_ss(d, s[k], S[k], p, pipe);
            EXPECT_EQ(block[k].sold, one.sold) << k;
            EXPECT_EQ(block[k].lost, one.lost) << k;
            EXPECT_EQ(block[k].on_hand, one.on_hand) << k;
            EXPECT_EQ(block[k].orders, one.orders) << k;
        }
    }
}

}  // namespace
