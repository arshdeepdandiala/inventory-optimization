import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from inventory_optimization.demand import DemandDist, fit_quantiles, quantile_levels
from inventory_optimization.newsvendor import critical_ratio, expected_outcome, optimal_quantity
from inventory_optimization.policy import (
    cost_optimal_csl,
    order_up_to_for_csl,
    order_up_to_for_fill,
)
from inventory_optimization.service import cycle_service_level, fill_rate

L0 = stats.norm.pdf(0)  # standard normal loss at z = 0: 0.3989


def test_normal_shortage_matches_the_loss_function() -> None:
    d = DemandDist.of("normal", 100, 20**2)
    assert d.expected_shortage(100)[0] == pytest.approx(20 * L0)
    assert d.expected_shortage(-50)[0] == pytest.approx(150, rel=1e-6)


def test_gamma_shortage_matches_numerical_integration() -> None:
    d = DemandDist.of("gamma", 10, 9)
    k, theta = 100 / 9, 0.9
    for s in (0.0, 8.0, 12.0, 25.0):
        brute = integrate.quad(lambda x, s=s: (x - s) * stats.gamma.pdf(x, k, scale=theta), s, 200)[
            0
        ]
        assert d.expected_shortage(s)[0] == pytest.approx(brute, abs=1e-7)


@pytest.mark.parametrize(("var", "pmf"), [(25.0, stats.nbinom(100 / 15, 0.4).pmf), (10.0, None)])
def test_discrete_shortage_matches_a_brute_sum(var, pmf) -> None:
    pmf = pmf or stats.poisson(10).pmf  # var <= mean falls back to Poisson
    d = DemandDist.of("negbin", 10, var)
    x = np.arange(500)
    for s in (0.0, 7.0, 12.5):
        assert d.expected_shortage(s)[0] == pytest.approx((np.maximum(x - s, 0) * pmf(x)).sum())


def test_zero_mean_rows_are_a_point_mass_at_zero() -> None:
    d = DemandDist.of(["gamma", "negbin"], [0.0, 0.0], [1.0, 1.0])
    np.testing.assert_allclose(d.ppf(0.99), 0.0)
    np.testing.assert_allclose(d.expected_shortage(3.0), 0.0)
    np.testing.assert_allclose(fill_rate(d, 0.0, d.mean), 1.0)


def test_scaling_keeps_the_family_and_scales_mean_and_variance() -> None:
    d = DemandDist.of("gamma", 20, 40).scaled(days=7, horizon=10)
    assert d.family[0] == "gamma"
    assert (d.mean[0], d.var[0]) == pytest.approx((14, 28))


def test_unknown_family_is_rejected() -> None:
    with pytest.raises(ValueError, match="lognormal"):
        DemandDist.of("lognormal", 1, 1)


@pytest.mark.parametrize("family", ["normal", "gamma", "negbin"])
def test_fit_recovers_the_family_that_made_the_quantiles(family) -> None:
    mean, var = np.array([4.0, 30.0]), np.array([16.0, 300.0])
    truth = DemandDist.of(family, mean, var)
    q = {f"q{round(u * 100)}": truth.ppf(u) for u in quantile_levels()}
    df = pd.DataFrame({"mean": mean, **q})
    dist, err = fit_quantiles(df)
    # At mean 4 the families look different. At mean 30 a gamma and a negative binomial with
    # the same moments are nearly the same, so only the fit quality is checked there.
    assert dist.family[0] == family
    np.testing.assert_allclose(dist.var[0], var[0], rtol=0.15)  # grid step is about 13%
    assert (err.min(axis=1) < 0.05).all()


def test_fill_rate_solver_returns_the_smallest_whole_level() -> None:
    risk = DemandDist.of(["normal", "gamma", "negbin"], [50.0, 5.0, 2.0], [100.0, 20.0, 6.0])
    cycle = risk.mean * 0.7  # R = 7 of R + L = 10 days
    s = order_up_to_for_fill(risk, cycle, 0.95)
    assert (s == np.round(s)).all()
    assert (fill_rate(risk, s, cycle) >= 0.95).all()
    assert (fill_rate(risk, s - 1, cycle) < 0.95).all()


def test_csl_level_is_the_quantile() -> None:
    risk = DemandDist.of("normal", 100, 400)
    s = order_up_to_for_csl(risk, 0.95)
    assert s[0] == np.ceil(100 + 1.6449 * 20)
    assert cycle_service_level(risk, s)[0] >= 0.95


def test_cost_optimal_csl() -> None:
    # b = 9, holding 1/7 per day over a 7-day review: alpha = 9 / (9 + 1) = 0.9
    assert cost_optimal_csl(1 / 7, 9.0, 7) == pytest.approx(0.9)


def test_newsvendor_at_a_symmetric_critical_ratio() -> None:
    # price 10, cost 6, salvage 2: c_u = c_o = 4, so q* is the median of N(100, 20^2)
    d = DemandDist.of("normal", 100, 400)
    assert critical_ratio(10, 6, 2) == pytest.approx(0.5)
    q = optimal_quantity(d, 10, 6, 2)
    assert q[0] == pytest.approx(100)
    out = expected_outcome(d, q, 10, 6, 2)
    assert out.lost[0] == pytest.approx(20 * L0)
    assert out.profit[0] == pytest.approx(10 * (100 - 20 * L0) + 2 * 20 * L0 - 600)
