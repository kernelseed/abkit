"""CUPED: variance reduction using pre-experiment data.

Reference: Deng, Xu, Kohavi & Walker (2013), "Improving the Sensitivity of
Online Controlled Experiments by Utilizing Pre-Experiment Data".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats


@dataclass(frozen=True)
class EffectEstimate:
    """A treatment effect (treatment minus control) with its uncertainty."""

    effect: float
    std_error: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def ci_width(self) -> float:
        """Full width of the confidence interval."""
        return self.ci_high - self.ci_low


def cuped_theta(y: ArrayLike, x: ArrayLike) -> float:
    """Return theta = cov(Y, X) / var(X), the variance-minimising coefficient.

    Args:
        y: In-experiment metric, one value per user (both arms pooled).
        x: Pre-experiment covariate for the same users. It must be measured
            before assignment, otherwise the adjustment can bias the effect.
    """
    y_arr, x_arr = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    if y_arr.ndim != 1 or y_arr.shape != x_arr.shape:
        raise ValueError("y and x must be 1-D arrays of the same length")
    if not (np.isfinite(y_arr).all() and np.isfinite(x_arr).all()):
        raise ValueError("y and x must not contain NaN or inf; impute missing covariates")
    if y_arr.size < 2:
        raise ValueError("need at least two users")
    x_centred = x_arr - x_arr.mean()
    sum_sq = float(x_centred @ x_centred)
    if sum_sq == 0:
        return 0.0  # a constant covariate carries no information
    # The (n - 1) factors of the covariance and the variance cancel.
    return float((y_arr - y_arr.mean()) @ x_centred) / sum_sq


def cuped_adjust(
    y: ArrayLike, x: ArrayLike, theta: float, x_mean: float
) -> NDArray[np.float64]:
    """Return the adjusted metric ``y - theta * (x - x_mean)``.

    Use the same ``theta`` and ``x_mean`` for both arms; arm-specific values
    of ``x_mean`` would remove exactly the imbalance CUPED corrects for.
    """
    return np.asarray(y, dtype=float) - theta * (np.asarray(x, dtype=float) - x_mean)


def difference_in_means(
    y_control: ArrayLike, y_treatment: ArrayLike, alpha: float = 0.05
) -> EffectEstimate:
    """Estimate treatment minus control with a Welch t interval."""
    yc, yt = np.asarray(y_control, dtype=float), np.asarray(y_treatment, dtype=float)
    if min(yc.size, yt.size) < 2:
        raise ValueError("need at least two users per arm")
    if not (np.isfinite(yc).all() and np.isfinite(yt).all()):
        raise ValueError("the metric must not contain NaN or inf")
    vc, vt = yc.var(ddof=1) / yc.size, yt.var(ddof=1) / yt.size
    se = float(np.sqrt(vc + vt))
    if se == 0:
        raise ValueError("the metric has zero variance in both arms")
    df = (vc + vt) ** 2 / (vc**2 / (yc.size - 1) + vt**2 / (yt.size - 1))
    effect = float(yt.mean() - yc.mean())
    margin = float(stats.t.ppf(1 - alpha / 2, df)) * se
    return EffectEstimate(
        effect=effect,
        std_error=se,
        ci_low=effect - margin,
        ci_high=effect + margin,
        p_value=float(2 * stats.t.sf(abs(effect) / se, df)),
    )


def cuped_estimate(
    y_control: ArrayLike,
    x_control: ArrayLike,
    y_treatment: ArrayLike,
    x_treatment: ArrayLike,
    alpha: float = 0.05,
) -> EffectEstimate:
    """Estimate the treatment effect on the CUPED-adjusted metric.

    Theta and the covariate mean are computed on both arms pooled.
    """
    x_all = np.concatenate([np.asarray(x_control), np.asarray(x_treatment)])
    y_all = np.concatenate([np.asarray(y_control), np.asarray(y_treatment)])
    theta, x_mean = cuped_theta(y_all, x_all), float(x_all.mean())
    return difference_in_means(
        cuped_adjust(y_control, x_control, theta, x_mean),
        cuped_adjust(y_treatment, x_treatment, theta, x_mean),
        alpha=alpha,
    )


def variance_reduction(plain: EffectEstimate, adjusted: EffectEstimate) -> float:
    """Share of the estimator's variance removed, e.g. 0.49 for 49%.

    Required sample size is proportional to variance, so this is also the
    share of users saved at equal precision. In theory it equals
    corr(Y, X) ** 2.
    """
    return 1 - (adjusted.std_error / plain.std_error) ** 2
