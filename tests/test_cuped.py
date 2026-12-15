import numpy as np
import pytest
from scipy import stats

from abkit import (
    cuped_adjust,
    cuped_estimate,
    cuped_theta,
    difference_in_means,
    variance_reduction,
)


def simulate(rng, n, rho, effect=0.0):
    """One experiment: standard-normal metric with corr(Y, X) = rho."""
    x = rng.standard_normal((2, n))
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal((2, n))
    y[1] += effect
    return y[0], x[0], y[1], x[1]


def test_theta_is_the_regression_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 2, 500)
    y = 3 * x + rng.normal(size=500)
    assert cuped_theta(y, x) == pytest.approx(stats.linregress(x, y).slope)


def test_theta_is_zero_for_a_constant_covariate():
    assert cuped_theta([1, 2, 3], [7, 7, 7]) == 0


def test_theta_rejects_bad_shapes():
    with pytest.raises(ValueError):
        cuped_theta([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        cuped_theta([1], [1])
    with pytest.raises(ValueError):
        cuped_theta([1, 2, 3], [1, np.nan, 3])


def test_adjustment_keeps_the_mean_and_removes_correlation():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 3, 1000)
    y = 2 * x + rng.normal(size=1000)
    adjusted = cuped_adjust(y, x, cuped_theta(y, x), x.mean())
    assert adjusted.mean() == pytest.approx(y.mean())
    assert np.corrcoef(adjusted, x)[0, 1] == pytest.approx(0, abs=1e-9)


def test_difference_in_means_matches_scipy_welch():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 80), rng.normal(0.4, 2, 120)
    ours, ref = difference_in_means(a, b), stats.ttest_ind(b, a, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert ours.p_value == pytest.approx(ref.pvalue)
    assert (ours.ci_low, ours.ci_high) == pytest.approx((ci.low, ci.high))
    assert ours.ci_width == pytest.approx(ci.high - ci.low)


def test_difference_in_means_rejects_degenerate_input():
    with pytest.raises(ValueError):
        difference_in_means([1], [1, 2])
    with pytest.raises(ValueError):
        difference_in_means([1, 1], [2, 2])
    with pytest.raises(ValueError):
        difference_in_means([1, np.nan], [2, 3])


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.5, 0.7])
def test_variance_reduction_equals_rho_squared(rho):
    yc, xc, yt, xt = simulate(np.random.default_rng(3), 100_000, rho, effect=0.05)
    reduction = variance_reduction(
        difference_in_means(yc, yt), cuped_estimate(yc, xc, yt, xt)
    )
    assert reduction == pytest.approx(rho**2, abs=0.01)


def test_cuped_is_unbiased_with_honest_intervals():
    rng, truth = np.random.default_rng(4), 0.1
    runs = [cuped_estimate(*simulate(rng, 500, 0.7, truth)) for _ in range(2000)]
    effects = np.array([r.effect for r in runs])
    coverage = np.mean([r.ci_low <= truth <= r.ci_high for r in runs])
    assert effects.mean() == pytest.approx(truth, abs=4 * effects.std() / np.sqrt(2000))
    assert coverage == pytest.approx(0.95, abs=0.02)
