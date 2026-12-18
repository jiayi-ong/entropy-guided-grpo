"""Leave-one-draw-out cross-fitting of a pick among many settings (Eq. E10.16).

A screen that picks the best of many settings, and reports the winner's value on the same
data, overstates that value: part of the winner's lead is sampling noise (the winner's curse).
When the data come in independent draws, such as separate E11 runs with their own sampler
seeds, the pick can be made on every draw but one and read on the draw left out. Doing this for
each draw in turn gives held-out values whose mean estimates how well the picking rule does on
new samples. The final pick, the one that is used, is made on all draws (`pick_best`).

Both functions take the scoring and the eligibility rules as functions of (setting, draws), so
the same code serves any screen and any number of draws. A rule that pools draws decides
itself how (a mean, or a pooled estimate).
"""

import math
from collections.abc import Callable, Hashable, Sequence
from typing import Any, TypeVar

Setting = TypeVar("Setting", bound=Hashable)


def pick_best(
    settings: Sequence[Setting],
    draws: list[str],
    score: Callable[[Setting, list[str]], float],
    eligible: Callable[[Setting, list[str]], bool],
) -> Setting | None:
    """The eligible setting with the highest score on the given draws.

    Args:
        settings: The candidates, in a fixed order; a tie goes to the one listed first.
        draws: The draws the pick may use.
        score: The value to maximize, computed on a list of draws. A NaN score never wins.
        eligible: Whether a setting may be picked, judged on the same list of draws.

    Returns:
        The picked setting, or None if no eligible setting has a finite score.
    """
    best: Setting | None = None
    best_score = -math.inf
    for setting in settings:
        if not eligible(setting, draws):
            continue
        value = score(setting, draws)
        if not math.isnan(value) and value > best_score:
            best, best_score = setting, value
    return best


def leave_one_draw_out(
    settings: Sequence[Setting],
    draws: Sequence[str],
    score: Callable[[Setting, list[str]], float],
    eligible: Callable[[Setting, list[str]], bool],
) -> list[dict[str, Any]]:
    """For each draw: the pick made on the other draws, and how it does on the draw left out.

    Args:
        settings: The candidates, as in `pick_best`.
        draws: Two or more independent draws, each named once.
        score: As in `pick_best`; also used to read the pick on the held-out draw.
        eligible: As in `pick_best`; also checked on the held-out draw.

    Returns:
        One row per held-out draw, in the order of `draws`: "held_out", "pick" (None if
        nothing was eligible), "held_in_score" (the pick's score on the other draws),
        "held_out_score" (its score on the held-out draw; NaN without a pick) and
        "held_out_eligible" (False without a pick).

    Raises:
        ValueError: With fewer than two draws, or a draw named twice.
    """
    if len(draws) < 2 or len(set(draws)) != len(draws):
        raise ValueError(f"Cross-fitting needs two or more distinct draws, got {list(draws)}.")
    rows: list[dict[str, Any]] = []
    for held_out in draws:
        rest = [draw for draw in draws if draw != held_out]
        chosen = pick_best(settings, rest, score, eligible)
        if chosen is None:
            rows.append({"held_out": held_out, "pick": None, "held_in_score": math.nan,
                         "held_out_score": math.nan, "held_out_eligible": False})  # fmt: skip
            continue
        rows.append({
            "held_out": held_out,
            "pick": chosen,
            "held_in_score": score(chosen, rest),
            "held_out_score": score(chosen, [held_out]),
            "held_out_eligible": bool(eligible(chosen, [held_out])),
        })  # fmt: skip
    return rows
