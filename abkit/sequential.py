"""Sequential testing: the cost of peeking, and ways to peek safely.

A z statistic recomputed as data accumulates behaves like Brownian motion
observed at information fractions t = n / n_max: B(t) = Z(t) * sqrt(t) has
independent normal increments. Everything here except mSPRT builds on that.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

FloatArray = NDArray[np.float64]

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(401)
_Z_LIMIT = 8.0  # |Z| beyond this has probability ~1e-15 under H0
_MIN_SPEND = 1e-12


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def _check_times(times: ArrayLike) -> FloatArray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("times must be a non-empty 1-D array")
    if not (t[0] > 0 and t[-1] <= 1 + 1e-12 and (np.diff(t) > 0).all()):
        raise ValueError("times must be strictly increasing within (0, 1]")
    return t


def _crossing(
    limit: float, grid: FloatArray, mass: FloatArray, step: float, drift: float
) -> float:
    """P(no crossing so far, then |B| > limit at this look)."""
    sd, mean = np.sqrt(step), grid + drift * step
    tail = stats.norm.sf((limit - mean) / sd) + stats.norm.cdf((-limit - mean) / sd)
    return float(mass @ tail)


def _propagate(
    limit: float, grid: FloatArray, mass: FloatArray, step: float, drift: float
) -> tuple[FloatArray, FloatArray]:
    """Sub-density of B at this look, restricted to |B| <= limit.

    Returned as Gauss-Legendre nodes and the probability mass at each node.
    """
    new_grid = _NODES * limit
    density = stats.norm.pdf(
        new_grid[:, None], loc=grid[None, :] + drift * step, scale=np.sqrt(step)
    )
    return new_grid, _WEIGHTS * limit * (density @ mass)


def crossing_probabilities(
    bounds: ArrayLike, times: ArrayLike, drift: float = 0.0
) -> FloatArray:
    """Cumulative probability that |Z| has exceeded its bound by each look.

    Computed by recursive numerical integration (Armitage, McPherson & Rowe,
    1969), so no simulation noise.

    Args:
        bounds: Critical |z| at each look; ``inf`` means "do not stop here".
        times: Information fraction at each look, increasing within (0, 1].
        drift: E[Z] at t = 1. Zero gives the false positive rate; a fixed
            test with 80% power at alpha = 0.05 has a drift of about 2.80.

    Returns:
        Array of cumulative crossing probabilities, one per look.
    """
    t = _check_times(times)
    z = np.asarray(bounds, dtype=float)
    if z.shape != t.shape:
        raise ValueError("bounds and times must have the same length")
    if not (z > 0).all():  # also rejects NaN
        raise ValueError("bounds must be positive")
    grid, mass = np.zeros(1), np.ones(1)  # B(0) = 0 with certainty
    crossed, previous, out = 0.0, 0.0, []
    for z_k, t_k in zip(z, t):
        step = t_k - previous
        limit = z_k * np.sqrt(t_k)
        if np.isfinite(limit):
            crossed += _crossing(limit, grid, mass, step, drift)
        else:  # integrate over a range wide enough to hold all the mass
            limit = (_Z_LIMIT + abs(drift)) * np.sqrt(t_k)
        grid, mass = _propagate(limit, grid, mass, step, drift)
        previous = t_k
        out.append(crossed)
    return np.array(out)


def obf_alpha_spent(times: ArrayLike, alpha: float = 0.05) -> FloatArray:
    """Cumulative two-sided alpha spent by each look, O'Brien-Fleming style.

    Lan & DeMets (1983) spending function, applied with alpha / 2 to each
    side: almost nothing is spent early, and exactly alpha by t = 1.
    """
    _check_alpha(alpha)
    t = _check_times(times)
    return 4 * stats.norm.sf(stats.norm.ppf(1 - alpha / 4) / np.sqrt(t))


def obf_bounds(times: ArrayLike, alpha: float = 0.05) -> FloatArray:
    """Critical |z| at each look for the O'Brien-Fleming-type spending rule.

    Each bound is solved so that the chance of a first crossing at that look
    equals the alpha newly spent there. Looks so early that the spend is
    below 1e-12 get an infinite bound (no stopping) and carry it forward.
    """
    t = _check_times(times)
    spent = obf_alpha_spent(t, alpha)
    grid, mass = np.zeros(1), np.ones(1)
    used, previous, bounds = 0.0, 0.0, []
    for t_k, target in zip(t, spent):
        step, root_t = t_k - previous, np.sqrt(t_k)
        to_spend = target - used
        if to_spend < _MIN_SPEND:
            bound, limit = np.inf, _Z_LIMIT * root_t
        else:
            bound = optimize.brentq(
                lambda z: _crossing(z * root_t, grid, mass, step, 0.0) - to_spend,
                0.01,
                _Z_LIMIT,
                xtol=1e-10,
            )
            limit, used = bound * root_t, target
        grid, mass = _propagate(limit, grid, mass, step, 0.0)
        previous = t_k
        bounds.append(bound)
    return np.array(bounds)


def bonferroni_bounds(n_looks: int, alpha: float = 0.05) -> FloatArray:
    """Constant critical |z| that splits alpha equally across planned looks."""
    _check_alpha(alpha)
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1")
    return np.full(n_looks, stats.norm.ppf(1 - alpha / (2 * n_looks)))


def msprt_p_values(
    effect: ArrayLike, std_error: ArrayLike, tau: float
) -> FloatArray:
    """Always-valid p-values from the mixture SPRT, looks on the last axis.

    The likelihood ratio of H1 to H0 is averaged over a N(0, tau^2) prior on
    the effect. Under H0 it is a martingale, so P(it ever exceeds 1 / alpha)
    is at most alpha (Ville's inequality), whatever the number of looks. The
    guarantee is asymptotic here because the standard error is estimated.

    Args:
        effect: Estimated effect at each look.
        std_error: Its standard error at each look (positive).
        tau: Prior standard deviation of the effect. It changes power, not
            validity; the MDE is a sensible choice. Fix it in advance.

    Returns:
        Running p-values that never increase from one look to the next.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    d = np.asarray(effect, dtype=float)
    v = np.asarray(std_error, dtype=float) ** 2
    if not (v > 0).all() or not np.isfinite(d).all():
        raise ValueError("effects must be finite and standard errors positive")
    log_lr = 0.5 * np.log(v / (v + tau**2)) + d**2 * tau**2 / (2 * v * (v + tau**2))
    return np.minimum.accumulate(np.exp(-np.maximum(log_lr, 0.0)), axis=-1)


def first_rejection(reject: ArrayLike) -> NDArray[np.int64]:
    """Index of the first True along the last axis, or -1 if there is none."""
    r = np.asarray(reject, dtype=bool)
    return np.where(r.any(axis=-1), r.argmax(axis=-1), -1)


def simulate_cumulative_conversions(
    rng: np.random.Generator,
    n_experiments: int,
    n_looks: int,
    users_per_look: int,
    rate: float,
) -> NDArray[np.int64]:
    """Cumulative conversions for one arm at each look.

    Summing Bernoulli users within a look gives a binomial, so drawing
    binomials is exactly equivalent to simulating individual users.

    Returns:
        Integer array of shape ``(n_experiments, n_looks)``.
    """
    daily = rng.binomial(users_per_look, rate, size=(n_experiments, n_looks))
    return daily.cumsum(axis=1)
