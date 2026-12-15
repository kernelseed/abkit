"""Sample ratio mismatch (SRM): did users land in the arms as designed?"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    """Outcome of an SRM check."""

    chi2: float
    p_value: float
    expected: tuple[float, ...]
    is_mismatch: bool


def srm_test(
    observed: Sequence[int],
    expected_ratio: Sequence[float] | None = None,
    alpha: float = 0.001,
) -> SRMResult:
    """Chi-square goodness-of-fit test of observed arm counts.

    Args:
        observed: Users observed in each arm (two or more arms).
        expected_ratio: Designed split, in any scale (``[1, 1]`` equals
            ``[0.5, 0.5]``). Defaults to an equal split.
        alpha: Alarm threshold. 0.001 is stricter than the usual 0.05
            because the check runs on every experiment and an alarm
            invalidates the result.

    Returns:
        The statistic, p-value, expected counts, and whether p < alpha.
    """
    counts = np.asarray(observed, dtype=float)
    if counts.ndim != 1 or counts.size < 2:
        raise ValueError("need counts for at least two arms")
    if not (np.isfinite(counts) & (counts >= 0)).all() or counts.sum() == 0:
        raise ValueError("counts must be finite, non-negative and not all zero")
    ratio = (
        np.ones_like(counts)
        if expected_ratio is None
        else np.asarray(expected_ratio, dtype=float)
    )
    if ratio.shape != counts.shape or not (np.isfinite(ratio) & (ratio > 0)).all():
        raise ValueError("expected_ratio needs one positive number per arm")
    expected = counts.sum() * ratio / ratio.sum()
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    p_value = float(stats.chi2.sf(chi2, df=counts.size - 1))
    return SRMResult(chi2, p_value, tuple(expected.tolist()), p_value < alpha)
