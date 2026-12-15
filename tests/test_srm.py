import numpy as np
import pytest
from scipy import stats

from abkit import srm_test


@pytest.mark.parametrize(
    "observed, ratio",
    [([5000, 5200], [1, 1]), ([900, 98, 1010], [0.45, 0.05, 0.5])],
)
def test_matches_scipy_chisquare(observed, ratio):
    expected = sum(observed) * np.array(ratio) / sum(ratio)
    reference = stats.chisquare(observed, expected)
    result = srm_test(observed, ratio)
    assert result.chi2 == pytest.approx(reference.statistic)
    assert result.p_value == pytest.approx(reference.pvalue)
    assert result.expected == pytest.approx(tuple(expected))


def test_perfect_split_passes_and_broken_split_fails():
    assert srm_test([1000, 1000]).p_value == 1
    assert not srm_test([1000, 1000]).is_mismatch
    assert srm_test([50_000, 48_000]).is_mismatch


def test_unequal_design_is_not_flagged():
    assert not srm_test([9000, 1000], [9, 1]).is_mismatch
    assert srm_test([9000, 1000]).is_mismatch


def test_false_alarm_rate_matches_alpha():
    a = np.random.default_rng(0).binomial(10_000, 0.5, 4000)
    alarms = np.mean([srm_test([k, 10_000 - k], alpha=0.05).is_mismatch for k in a])
    assert alarms == pytest.approx(0.05, abs=0.015)


@pytest.mark.parametrize(
    "args", [([100],), ([-1, 5],), ([0, 0],), ([5, 5], [1]), ([5, 5], [1, 0]),
     ([float("nan"), 5],), ([5, 5], [1, float("nan")])]
)
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        srm_test(*args)
