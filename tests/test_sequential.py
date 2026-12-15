import numpy as np
import pytest
from scipy import stats

from abkit import (
    bonferroni_bounds,
    crossing_probabilities,
    first_rejection,
    msprt_p_values,
    obf_alpha_spent,
    obf_bounds,
    simulate_cumulative_conversions,
)

Z95 = stats.norm.ppf(0.975)


def looks(k):
    return np.arange(1, k + 1) / k


@pytest.mark.parametrize("k, published", [(1, 0.05), (2, 0.083), (5, 0.142), (10, 0.193)])
def test_peeking_error_matches_published_table(k, published):
    # Armitage, McPherson & Rowe (1969)
    rate = crossing_probabilities(np.full(k, Z95), looks(k))[-1]
    assert rate == pytest.approx(published, abs=0.0006)


def test_single_look_with_drift_is_ordinary_power():
    power = crossing_probabilities([Z95], [1.0], drift=2.8016)[0]
    assert power == pytest.approx(0.80, abs=1e-4)


def test_crossing_probabilities_match_simulation_under_drift():
    t, bounds, drift = looks(5), obf_bounds(looks(5)), 2.0
    steps = np.random.default_rng(0).normal(drift / 5, np.sqrt(1 / 5), (200_000, 5))
    z = steps.cumsum(axis=1) / np.sqrt(t)
    simulated = np.logical_or.accumulate(np.abs(z) > bounds, axis=1).mean(axis=0)
    assert crossing_probabilities(bounds, t, drift) == pytest.approx(simulated, abs=0.005)


def test_infinite_bound_means_no_stopping():
    out = crossing_probabilities([np.inf, Z95], [0.5, 1.0])
    assert out[0] == 0
    assert out[1] == pytest.approx(0.05, abs=1e-6)


def test_obf_bounds_match_published_values():
    # Lan-DeMets O'Brien-Fleming-type bounds, five looks, two-sided 0.05
    assert obf_bounds(looks(5)) == pytest.approx([4.8769, 3.3569, 2.6803, 2.2898, 2.0310], abs=2e-4)


@pytest.mark.parametrize("k", [1, 5, 30, 200])
def test_obf_spends_exactly_alpha(k):
    t = looks(k)
    assert obf_alpha_spent(t)[-1] == pytest.approx(0.05)
    assert crossing_probabilities(obf_bounds(t), t)[-1] == pytest.approx(0.05, abs=1e-6)


def test_bonferroni_bounds():
    assert bonferroni_bounds(1)[0] == pytest.approx(Z95)
    bounds = bonferroni_bounds(30)
    assert 30 * 2 * stats.norm.sf(bounds[0]) == pytest.approx(0.05)
    assert crossing_probabilities(bounds, looks(30))[-1] < 0.05


def test_msprt_closed_form_equals_numerical_mixture():
    effect, se, tau = 0.03, 0.01, 0.02
    theta = np.linspace(-0.3, 0.3, 200_001)
    ratio = stats.norm.pdf(effect, theta, se) / stats.norm.pdf(effect, 0, se)
    mixture = np.trapezoid(ratio * stats.norm.pdf(theta, 0, tau), theta)
    assert msprt_p_values([effect], [se], tau)[0] == pytest.approx(1 / mixture, rel=1e-6)


def test_msprt_controls_error_under_continuous_peeking():
    n = np.arange(1, 501)
    data = np.random.default_rng(1).standard_normal((4000, 500))
    p = msprt_p_values(data.cumsum(axis=1) / n, 1 / np.sqrt(n), tau=0.2)
    assert (np.diff(p, axis=1) <= 0).all()
    assert p.max() <= 1
    assert (p[:, -1] < 0.05).mean() < 0.05


def test_first_rejection():
    reject = [[False, True, True], [False, False, False], [True, False, False]]
    assert first_rejection(reject).tolist() == [1, -1, 0]


def test_simulated_conversions_are_cumulative_and_reproducible():
    args = (200, 10, 500, 0.1)
    a = simulate_cumulative_conversions(np.random.default_rng(7), *args)
    b = simulate_cumulative_conversions(np.random.default_rng(7), *args)
    assert a.shape == (200, 10)
    assert (a == b).all()
    assert (np.diff(a, axis=1) >= 0).all()
    assert a[:, -1].mean() / 5000 == pytest.approx(0.1, abs=0.002)


@pytest.mark.parametrize(
    "call",
    [
        lambda: crossing_probabilities([2, 2], [0.5]),
        lambda: crossing_probabilities([0, 2], [0.5, 1]),
        lambda: obf_bounds([]),
        lambda: obf_bounds([0.5, 0.5]),
        lambda: obf_bounds([0.5, 1.5]),
        lambda: bonferroni_bounds(0),
        lambda: msprt_p_values([0.1], [0.1], tau=0),
        lambda: msprt_p_values([0.1], [0.0], tau=1),
        lambda: msprt_p_values([np.nan], [0.1], tau=1),
        lambda: crossing_probabilities([np.nan, 2], [0.5, 1]),
        lambda: obf_bounds([0.5, np.nan]),
        lambda: obf_bounds([0.5, 1], alpha=1.5),
        lambda: bonferroni_bounds(5, alpha=2),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
