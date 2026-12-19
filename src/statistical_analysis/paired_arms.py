"""E14's test of H1: arm I against arm B at the same config, in pairs of training runs.

The two runs of a pair share their seed, so they start from the same adapter and see the same games
in the same order; only the reward differs. The training run is the unit: each pair gives one
difference, and the interval is over pairs.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from statistical_analysis.bootstrap import seed_t_interval

SUPPORTED = "H1 supported"
NO_LARGE_GAIN = "no gain as large as 10%"
INCONCLUSIVE = "inconclusive"
TOO_FEW = "too few pairs"


def h1_verdict(
    pairs: pd.DataFrame, *, relative_gain: float, success_margin: float, level: float
) -> dict[str, Any]:
    """Apply the verdict rule that was fixed before the runs (Eq. E14.2).

    D_s = M_B - M_I for each complete pair s: how many moves the information bonus saves.

    - "H1 supported": the interval is above 0, the mean is at least 10% of arm B's M, and success
      is at most 2 percentage points lower.
    - "no gain as large as 10%": the whole interval is below 10% of arm B's M.
    - "inconclusive": anything else.

    Args:
        pairs: One row per pair with M_B, M_I, success_B and success_I on the test games. Rows
            with a missing value are left out.
        relative_gain: The smallest gain H1 claims, as a share of arm B's M.
        success_margin: The largest accepted drop in success.
        level: The interval's coverage.

    Returns:
        verdict, pairs, mean, low, high, threshold and success_change. The numbers are None when
        there are fewer than two complete pairs.
    """
    complete = pairs.dropna(subset=["M_B", "M_I", "success_B", "success_I"])
    if len(complete) < 2:
        empty = dict.fromkeys(("mean", "low", "high", "threshold", "success_change"))
        return {"verdict": TOO_FEW, "pairs": len(complete), **empty}
    saved = (complete["M_B"] - complete["M_I"]).to_numpy(float)
    interval = seed_t_interval(saved[:, None], level=level)
    threshold = relative_gain * float(complete["M_B"].mean())
    success_change = float((complete["success_I"] - complete["success_B"]).mean())
    if (
        interval["low"] > 0
        and interval["mean"] >= threshold
        and success_change >= -success_margin - 1e-12
    ):
        verdict = SUPPORTED
    elif interval["high"] < threshold:
        verdict = NO_LARGE_GAIN
    else:
        verdict = INCONCLUSIVE
    return {
        "verdict": verdict,
        "pairs": len(complete),
        **interval,
        "threshold": threshold,
        "success_change": success_change,
    }


def curve_area(points: Sequence[tuple[int, float]]) -> float:
    """The average height of a learning curve: its area (trapezoids) divided by its length.

    Args:
        points: (update, dev M), in order. Lower means the model learned more, or sooner.
    """
    updates, values = (np.array(column, dtype=float) for column in zip(*points, strict=True))
    return float(np.trapezoid(values, updates) / (updates[-1] - updates[0]))
