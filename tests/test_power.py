import math

import numpy as np
import pytest
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import power_proportions_2indep, proportions_ztest

from abkit import (
    power_means,
    power_proportions,
    sample_size_means,
    sample_size_proportions,
    two_proportion_ztest,
)


@pytest.mark.parametrize("baseline, mde", [(0.1, 0.01), (0.1, -0.02), (0.02, 0.004), (0.5, 0.05)])
@pytest.mark.parametrize("power", [0.8, 0.9])
def test_proportion_sample_size_close_to_statsmodels_arcsine(baseline, mde, power):
    # statsmodels.stats.power uses Cohen's h, a different approximation.
    h = 2 * math.asin(math.sqrt(baseline + mde)) - 2 * math.asin(math.sqrt(baseline))
    reference = NormalIndPower().solve_power(abs(h), alpha=0.05, power=power)
    assert sample_size_proportions(baseline, mde, power=power) == pytest.approx(reference, rel=0.01)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
def test_proportion_power_matches_statsmodels_pooled_test(ratio):
    # statsmodels' sample 1 is the treatment arm here, hence the inverted ratio.
    reference = power_proportions_2indep(
        diff=0.01, prop2=0.10, nobs1=8000 * ratio, ratio=1 / ratio, alpha=0.05
    ).power
    assert power_proportions(0.10, 0.01, 8000, ratio=ratio) == pytest.approx(reference, abs=1e-9)


@pytest.mark.parametrize("mde, sd", [(2, 40), (0.5, 1), (-3, 25)])
@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_means_sample_size_matches_statsmodels(mde, sd, ratio):
    reference = TTestIndPower().solve_power(abs(mde) / sd, alpha=0.05, power=0.8, ratio=ratio)
    assert sample_size_means(mde, sd, ratio=ratio) == math.ceil(reference)


def test_means_power_matches_statsmodels():
    reference = TTestIndPower().power(0.05, 5000, 0.05)
    assert power_means(2, 40, 5000) == pytest.approx(reference, abs=1e-9)


def test_sample_size_is_the_smallest_that_reaches_power():
    n = sample_size_proportions(0.1, 0.01)
    assert power_proportions(0.1, 0.01, n) >= 0.8 > power_proportions(0.1, 0.01, n - 1)
    n = sample_size_means(2, 40)
    assert power_means(2, 40, n) >= 0.8 > power_means(2, 40, n - 1)


def test_power_equals_alpha_when_there_is_no_effect():
    assert power_proportions(0.1, 0.0, 1000) == pytest.approx(0.05)
    assert power_means(0.0, 1.0, 1000) == pytest.approx(0.05)


@pytest.mark.parametrize(
    "call",
    [
        lambda: sample_size_proportions(0.1, 0.0),
        lambda: sample_size_proportions(0.95, 0.1),
        lambda: sample_size_proportions(0.1, 0.01, alpha=0),
        lambda: sample_size_proportions(0.1, 0.01, power=1),
        lambda: sample_size_means(0, 1),
        lambda: sample_size_means(1, 0),
        lambda: sample_size_means(1, 1, ratio=0),
        lambda: sample_size_means(1, 1, power=0.01),
        lambda: power_means(1, 1, 1),
        lambda: sample_size_proportions(0.5, 1e-7),
        lambda: power_proportions(0.1, 0.01, 0),
        lambda: power_means(1, float("nan"), 100),
        lambda: two_proportion_ztest(0, 0, 0, 0),
        lambda: two_proportion_ztest(20, 10, 5, 10),
        lambda: two_proportion_ztest(-1, 10, 5, 10),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


def test_ztest_matches_statsmodels_and_is_vectorised():
    z, p = two_proportion_ztest([100, 90], 1000, [130, 90], 1000)
    z_ref, p_ref = proportions_ztest([130, 100], [1000, 1000])
    assert z[0] == pytest.approx(z_ref)
    assert p[0] == pytest.approx(p_ref)
    assert (z[1], p[1]) == (0, 1)


def test_ztest_with_no_conversions_is_not_significant():
    z, p = two_proportion_ztest(0, 100, 0, 100)
    assert (float(z), float(p)) == (0, 1)
    assert not np.isnan(p)
