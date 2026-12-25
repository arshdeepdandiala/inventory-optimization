#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "iopt/rng.hpp"

namespace {

struct Moments {
    double mean = 0.0;
    double var = 0.0;
};

template <class Draw>
Moments moments(Draw draw, int n) {
    double sum = 0.0, sum2 = 0.0;
    for (int k = 0; k < n; ++k) {
        const double x = draw();
        sum += x;
        sum2 += x * x;
    }
    const double mean = sum / n;
    return {mean, sum2 / n - mean * mean};
}

TEST(Rng, SameSeedAndStreamGiveTheSameNumbers) {
    iopt::Rng a(42, 7), b(42, 7);
    for (int k = 0; k < 100; ++k) EXPECT_EQ(a.next(), b.next());
}

TEST(Rng, StreamsDiffer) {
    iopt::Rng a(42, 0), b(42, 1), c(43, 0);
    const auto x = a.next();
    EXPECT_NE(x, b.next());
    EXPECT_NE(x, c.next());
}

TEST(Rng, UniformIsInUnitIntervalWithMeanHalf) {
    iopt::Rng r(1, 0);
    const auto m = moments(
        [&] {
            const double u = r.uniform();
            EXPECT_GE(u, 0.0);
            EXPECT_LT(u, 1.0);
            return u;
        },
        200000);
    EXPECT_NEAR(m.mean, 0.5, 0.005);
    EXPECT_NEAR(m.var, 1.0 / 12.0, 0.002);
}

TEST(Rng, NormalHasZeroMeanUnitVariance) {
    iopt::Rng r(2, 0);
    const auto m = moments([&] { return r.normal(); }, 200000);
    EXPECT_NEAR(m.mean, 0.0, 0.01);
    EXPECT_NEAR(m.var, 1.0, 0.02);
}

class GammaMoments : public ::testing::TestWithParam<double> {};
TEST_P(GammaMoments, MatchShapeAndScale) {
    const double shape = GetParam(), scale = 2.5;
    iopt::Rng r(3, 0);
    const auto m = moments([&] { return r.gamma(shape, scale); }, 200000);
    EXPECT_NEAR(m.mean / (shape * scale), 1.0, 0.02);
    EXPECT_NEAR(m.var / (shape * scale * scale), 1.0, 0.05);
}
INSTANTIATE_TEST_SUITE_P(Shapes, GammaMoments, ::testing::Values(0.3, 1.0, 4.0, 50.0));

// Both Poisson branches: multiplication below 10, PTRS at 10 and above.
class PoissonMoments : public ::testing::TestWithParam<double> {};
TEST_P(PoissonMoments, MeanEqualsVariance) {
    const double lambda = GetParam();
    iopt::Rng r(4, 0);
    const auto m = moments(
        [&] {
            const double k = r.poisson(lambda);
            EXPECT_EQ(k, std::floor(k));
            EXPECT_GE(k, 0.0);
            return k;
        },
        200000);
    EXPECT_NEAR(m.mean / lambda, 1.0, 0.01);
    EXPECT_NEAR(m.var / lambda, 1.0, 0.03);
}
INSTANTIATE_TEST_SUITE_P(Means, PoissonMoments, ::testing::Values(0.2, 3.0, 9.9, 10.0, 37.0, 400.0));

TEST(Rng, CountDemandMatchesMeanAndVariance) {
    iopt::Rng r(5, 0);
    const auto over = moments([&] { return r.count(2.0, 8.0); }, 300000);  // negative binomial
    EXPECT_NEAR(over.mean, 2.0, 0.03);
    EXPECT_NEAR(over.var, 8.0, 0.25);
    const auto under = moments([&] { return r.count(0.5, 0.1); }, 300000);  // Poisson floor
    EXPECT_NEAR(under.mean, 0.5, 0.01);
    EXPECT_NEAR(under.var, 0.5, 0.02);
    EXPECT_EQ(r.count(0.0, 4.0), 0.0);
}

}  // namespace
