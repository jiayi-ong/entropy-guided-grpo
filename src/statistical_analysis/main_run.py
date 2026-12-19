"""E15's statistics: the learning-curve area, a contrast between two arms, and the verdict rule.

The design is fixed in docs/decision-2026-12-17-main-run.md. The training run is the unit of
analysis. Runs of different arms are not paired, even when they share a seed: E13 found that
runs with the same seed part from their second update, so pairs share nothing measurable. The
spread is therefore pooled over every run of every arm (Eq. E15.2), which gives the most degrees
of freedom the runs allow.

    D = mean(reference arm) - mean(treated arm)                                  (Eq. E15.2)
    se = s_pooled * sqrt(1 / n_reference + 1 / n_treated)
    interval = D -/+ t((1 + level) / 2, df) * se,   df = sum over arms of (n_arm - 1)

For M and the curve area, lower is better, so a positive D means the treated arm is better.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

from statistical_analysis.power import pooled_sd

SUPPORTED = "supported"
NO = "no gain as large as the bar"
INCONCLUSIVE = "inconclusive"


def curve_area(points: Sequence[tuple[int, float]]) -> float:
    """The average height of a learning curve: its trapezoid area divided by its length (Eq. E15.1).

    With E15's points 0, 20, 40 and 60 this is (M0 / 2 + M20 + M40 + M60 / 2) / 3. E14 uses
    the same definition. A lower area means the run learned more, or sooner.

    Args:
        points: (update, value) pairs, with the updates strictly increasing.

    Raises:
        ValueError: If there are fewer than two points, or the updates do not increase.
    """
    if len(points) < 2:
        raise ValueError("A curve area needs at least two points.")
    updates = np.array([update for update, _ in points], dtype=float)
    values = np.array([value for _, value in points], dtype=float)
    if not np.all(np.diff(updates) > 0):
        raise ValueError("The updates must increase strictly.")
    return float(np.trapezoid(values, updates) / (updates[-1] - updates[0]))


def pooled_contrast(
    values_by_arm: Mapping[str, Sequence[float]],
    *,
    reference: str,
    treated: str,
    level: float = 0.95,
) -> dict[str, Any]:
    """The difference between two arms' means, with a t interval from the spread of all arms.

    Every arm in `values_by_arm` contributes its spread and its degrees of freedom, including
    arms that are not compared here (Eq. E15.2). This assumes the arms share one spread; the
    returned `sd_by_arm` lets a reader check it.

    Args:
        values_by_arm: One value per training run, by arm (for example test M at update 60).
        reference: The arm whose mean comes first in D (arm B for H1).
        treated: The arm whose mean is subtracted (arm I).
        level: The interval's coverage.

    Returns:
        mean (D), low, high, se, df, sd_pooled, reference_mean, treated_mean, n_reference,
        n_treated and sd_by_arm (each arm's own standard deviation, None for a single run).

    Raises:
        ValueError: If either compared arm has no runs, if a value is not finite, or if no arm
            has two runs (there is then no spread to pool).
    """
    arrays = {arm: np.asarray(values, dtype=float) for arm, values in values_by_arm.items()}
    for arm in (reference, treated):
        if arm not in arrays or arrays[arm].size == 0:
            raise ValueError(f"Arm {arm} has no runs.")
    for arm, array in arrays.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Every value must be finite; arm {arm} has {array.tolist()}.")
    sd, freedom = pooled_sd([array for array in arrays.values() if array.size > 0])
    n_reference, n_treated = arrays[reference].size, arrays[treated].size
    se = sd * math.sqrt(1 / n_reference + 1 / n_treated)
    reference_mean, treated_mean = float(arrays[reference].mean()), float(arrays[treated].mean())
    mean = reference_mean - treated_mean
    half = float(stats.t.ppf((1 + level) / 2, freedom)) * se
    return {
        "mean": mean,
        "low": mean - half,
        "high": mean + half,
        "se": se,
        "df": freedom,
        "sd_pooled": sd,
        "reference_mean": reference_mean,
        "treated_mean": treated_mean,
        "n_reference": n_reference,
        "n_treated": n_treated,
        "sd_by_arm": {
            arm: float(array.std(ddof=1)) if array.size > 1 else None
            for arm, array in arrays.items()
        },
    }


def bar_verdict(contrast: Mapping[str, float], *, bar: float, extra_ok: bool = True) -> str:
    """Read a contrast's interval against 0 and a bar (the verdict rule, Eq. E15.3).

    | The contrast                                                  | Verdict                       |
    |---------------------------------------------------------------|-------------------------------|
    | low > 0, mean >= bar, and the extra condition holds           | "supported"                   |
    | high < bar                                                    | "no gain as large as the bar" |
    | anything else                                                 | "inconclusive"                |

    For H1 the bar is 10% of arm B's mean M, and the extra condition is that arm I loses at most
    2 points of wins (E14's Eq. E14.2, with this unpaired interval). For H2 the bar is 5% of the
    comparator arm's mean curve area, with no extra condition. A gain that is real but smaller
    than the bar (0 < low, high < bar) reads "no gain as large as the bar".

    Args:
        contrast: {"mean", "low", "high"}, for example from `pooled_contrast`.
        bar: The smallest gain the hypothesis claims, in the contrast's units.
        extra_ok: Whether the hypothesis's extra condition holds.

    Returns:
        One of SUPPORTED, NO and INCONCLUSIVE.
    """
    if contrast["low"] > 0 and contrast["mean"] >= bar and extra_ok:
        return SUPPORTED
    if contrast["high"] < bar:
        return NO
    return INCONCLUSIVE
