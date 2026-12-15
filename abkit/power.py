"""Power analysis for two-sample A/B tests, plus the tests being powered.

All tests are two-sided. "Control" is arm A, "treatment" is arm B, and
``ratio`` is always ``n_treatment / n_control``.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

_MAX_N = 10**12


def _check_common(alpha: float, ratio: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if ratio <= 0:
        raise ValueError("ratio must be positive")


def _check_proportions(baseline: float, mde: float) -> None:
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    if not 0 < baseline + mde < 1:
        raise ValueError("baseline + mde must be between 0 and 1")


def _smallest_n(power_at: Callable[[int], float], target: float, start: int = 2) -> int:
    """Return the smallest integer n >= start with ``power_at(n) >= target``.

    ``power_at`` must be increasing in n. Doubles until the target is
    bracketed, then bisects.
    """
    if power_at(start) >= target:
        return start
    low, high = start, start * 2
    while power_at(high) < target:
        low, high = high, high * 2
        if high > _MAX_N:
            raise ValueError("required sample size is implausibly large; check the MDE")
    while high - low > 1:
        mid = (low + high) // 2
        if power_at(mid) >= target:
            high = mid
        else:
            low = mid
    return high


def power_proportions(
    baseline: float,
    mde: float,
    n_control: float,
    alpha: float = 0.05,
    ratio: float = 1.0,
) -> float:
    """Power of the two-sided pooled z-test for two proportions.

    The rejection threshold uses the pooled variance (what the test computes
    under H0); the spread of the estimate uses the unpooled variance (what is
    true under H1).

    Args:
        baseline: Control conversion rate, e.g. 0.10.
        mde: Absolute difference to detect, e.g. 0.01 for 10% -> 11%.
        n_control: Users in the control arm.
        alpha: Two-sided significance level.
        ratio: n_treatment / n_control.

    Returns:
        Probability of rejecting H0 when the true difference is ``mde``.
    """
    _check_common(alpha, ratio)
    _check_proportions(baseline, mde)
    if not n_control > 0:
        raise ValueError("n_control must be positive")
    p1, p2 = baseline, baseline + mde
    n1, n2 = n_control, n_control * ratio
    p_bar = (n1 * p1 + n2 * p2) / (n1 + n2)
    se_null = math.sqrt(p_bar * (1 - p_bar) * (1 / n1 + 1 / n2))
    se_alt = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    threshold = stats.norm.ppf(1 - alpha / 2) * se_null
    delta = abs(mde)
    return float(
        stats.norm.sf((threshold - delta) / se_alt)
        + stats.norm.cdf((-threshold - delta) / se_alt)
    )


def sample_size_proportions(
    baseline: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> int:
    """Control-arm sample size for a two-sided test of two proportions.

    Args:
        baseline: Control conversion rate.
        mde: Minimum detectable effect as an absolute difference (non-zero).
        alpha: Two-sided significance level.
        power: Target power; must exceed alpha.
        ratio: n_treatment / n_control.

    Returns:
        Smallest control-arm n that reaches ``power``.
    """
    _check_common(alpha, ratio)
    _check_proportions(baseline, mde)
    if mde == 0:
        raise ValueError("mde must be non-zero")
    if not alpha < power < 1:
        raise ValueError("power must be between alpha and 1")
    return _smallest_n(
        lambda n: power_proportions(baseline, mde, n, alpha, ratio), power
    )


def power_means(
    mde: float,
    sd: float,
    n_control: float,
    alpha: float = 0.05,
    ratio: float = 1.0,
) -> float:
    """Exact power of the two-sided, equal-variance two-sample t-test.

    Args:
        mde: Absolute difference in means to detect.
        sd: Standard deviation of the metric, common to both arms.
        n_control: Users in the control arm.
        alpha: Two-sided significance level.
        ratio: n_treatment / n_control.

    Returns:
        Probability of rejecting H0 when the true difference is ``mde``.
    """
    _check_common(alpha, ratio)
    if not sd > 0:  # also rejects NaN
        raise ValueError("sd must be positive")
    n1, n2 = n_control, n_control * ratio
    df = n1 + n2 - 2
    if df <= 0:
        raise ValueError("need more than two users in total")
    noncentrality = abs(mde) / (sd * math.sqrt(1 / n1 + 1 / n2))
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    upper = stats.nct.sf(t_crit, df, noncentrality)
    # The wrong-sign tail is negligible once noncentrality is large, and SciPy
    # can return NaN there, so treat NaN as zero.
    lower = np.nan_to_num(stats.nct.cdf(-t_crit, df, noncentrality))
    return float(upper + lower)


def sample_size_means(
    mde: float,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.80,
    ratio: float = 1.0,
) -> int:
    """Control-arm sample size for a two-sided test of two means.

    The baseline mean does not enter the formula: only ``mde / sd`` matters.
    To plan for a relative lift, pass ``mde = baseline_mean * relative_lift``.

    Args:
        mde: Minimum detectable effect as an absolute difference (non-zero).
        sd: Standard deviation of the metric.
        alpha: Two-sided significance level.
        power: Target power; must exceed alpha.
        ratio: n_treatment / n_control.

    Returns:
        Smallest control-arm n that reaches ``power``.
    """
    _check_common(alpha, ratio)
    if mde == 0:
        raise ValueError("mde must be non-zero")
    if not alpha < power < 1:
        raise ValueError("power must be between alpha and 1")
    start = max(2, math.ceil(3 / (1 + ratio)))
    return _smallest_n(lambda n: power_means(mde, sd, n, alpha, ratio), power, start)


def two_proportion_ztest(
    conversions_control: ArrayLike,
    n_control: ArrayLike,
    conversions_treatment: ArrayLike,
    n_treatment: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two-sided pooled z-test for two proportions, vectorised over experiments.

    Returns:
        ``(z, p_value)``; z is positive when treatment converts better. If
        nobody (or everybody) converted there is no evidence: z = 0, p = 1.

    Raises:
        ValueError: If an arm is empty or conversions fall outside [0, n].
    """
    x1, n1, x2, n2 = (
        np.asarray(a, dtype=float)
        for a in (conversions_control, n_control, conversions_treatment, n_treatment)
    )
    for x, n in ((x1, n1), (x2, n2)):
        if not np.all((n > 0) & (x >= 0) & (x <= n)):  # also rejects NaN
            raise ValueError("need n > 0 and 0 <= conversions <= n in both arms")
    pooled = (x1 + x2) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    diff = x2 / n2 - x1 / n1
    z = np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)
    return z, 2 * stats.norm.sf(np.abs(z))
