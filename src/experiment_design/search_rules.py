"""The rules of E14's search: the next config, early stops, and the final choice.

Every rule was fixed before the first run, in configs/explore/search.json. The rules see arm B's
runs only: choosing a setting by the gap between arms I and B would tune the design on the very
result it is meant to test.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from experiment_design.search_model import (
    ScoreModel,
    ScoreObservation,
    expected_improvement,
    fit_model,
)
from experiment_design.search_space import Config, SearchSpace

SEARCH_SOURCE = "search-"  # this search's own runs; earlier experiments have other names


@dataclass(frozen=True)
class Proposal:
    """The next config and why: "start", "improve" or "repeat"."""

    config: Config
    reason: str


@dataclass(frozen=True)
class Choice:
    """The config for the H1 test.

    probability is the model's chance that it beats the default (None when no config was
    eligible), and seeds is how many finished runs of this search it has.
    """

    config: Config
    reason: str
    probability: float | None
    seeds: int


def next_config(
    space: SearchSpace,
    observations: Sequence[ScoreObservation],
    known: Sequence[Config],
    pending: Sequence[Config],
    *,
    run_number: int,
    settings: dict[str, Any],
) -> Proposal:
    """Choose the config of the next search run.

    1. The first runs spread evenly over the space, because earlier experiments say nothing
       about the KL weight or the temperature.
    2. Every third run from run 9 repeats the leading config on a new seed, until it has 3
       seeds, so one lucky run cannot win the search. (In simulations on 210 made-up score
       surfaces, every third run chose better configs than every fourth.)
    3. Every other run takes the config with the highest expected improvement.

    Args:
        space: The search space.
        observations: The scores so far, earlier experiments included.
        known: Every config already run, failed runs included. A new config keeps its distance
            from all of them.
        pending: The configs other sessions are running now.
        run_number: This run's number in the search, from 1.
        settings: configs/explore/search.json.
    """
    rules = settings["search"]
    taken = [*known, *pending]

    if run_number <= rules["start_points"]:
        start = space.sobol(rules["start_points"], rules["sobol_seed"])
        for config in far_from(space, start, taken, rules["minimum_distance"]):
            return Proposal(config, "start")

    model = fit_model(space, observations, seed=run_number)
    repeats = run_number >= rules["repeat_from"] and run_number % rules["repeat_every"] == 0
    leader = leading_config(model, observations) if repeats else None
    if leader is not None:
        seeds = len(finished_runs(observations, leader)) + list(pending).count(leader)
        if seeds < rules["max_seeds"]:
            return Proposal(leader, "repeat")

    spread = space.sobol(rules["candidates"], rules["sobol_seed"] + run_number)
    candidates = far_from(space, spread, taken, rules["minimum_distance"])
    mean, sd = model.with_pending(pending).marginals(
        np.array([space.scale(config) for config in candidates])
    )
    improvement = expected_improvement(mean, sd, best_predicted_score(model, observations))
    return Proposal(candidates[int(np.argmax(improvement))], "improve")


def far_from(
    space: SearchSpace, configs: Sequence[Config], taken: Sequence[Config], minimum: float
) -> list[Config]:
    """The configs at least `minimum` away from every config in taken, in the same order."""
    if not taken:
        return list(configs)
    new = np.array([space.scale(config) for config in configs])
    old = np.array([space.scale(config) for config in taken])
    nearest = np.linalg.norm(new[:, None, :] - old[None, :, :], axis=-1).min(axis=1)
    return [config for config, gap in zip(configs, nearest, strict=True) if gap >= minimum]


def finished_runs(
    observations: Sequence[ScoreObservation], config: Config
) -> list[ScoreObservation]:
    """This search's complete runs of a config; early-stopped runs do not count."""
    return [
        o
        for o in observations
        if o.config == config and o.extra_sd == 0 and o.source.startswith(SEARCH_SOURCE)
    ]


def leading_config(model: ScoreModel, observations: Sequence[ScoreObservation]) -> Config | None:
    """The config with the lowest predicted score among those this search has finished."""
    configs = [o.config for o in observations if finished_runs(observations, o.config)]
    if not configs:
        return None
    mean, _ = model.predict(configs)
    return configs[int(np.argmin(mean))]


def best_predicted_score(model: ScoreModel, observations: Sequence[ScoreObservation]) -> float:
    """The lowest predicted score over every config tried, or the prior mean before any run.

    The prediction, not the best single score, because the best of several noisy scores is too
    good on average.
    """
    configs = [o.config for o in observations] or [space_centre(model.space)]
    return float(model.predict(configs)[0].min())


def space_centre(space: SearchSpace) -> Config:
    """The middle of every range."""
    return space.unscale(np.full(len(space.dimensions), 0.5))


def finish_chance(change: float, best: float, stopping: dict[str, float]) -> float:
    """The chance that a run at update 40 finishes below the best predicted score.

    The final score is taken as normal around the change in dev M so far plus the average late
    change, with the spread seen in E12's four runs.
    """
    expected = change + stopping["late_change_mean"]
    return float(norm.cdf((best - expected) / stopping["late_change_sd"]))


def stop_reason(
    step: int,
    point: dict[str, float],
    model: ScoreModel,
    observations: Sequence[ScoreObservation],
    settings: dict[str, Any],
) -> str | None:
    """Say why a search run should stop now, or None to go on.

    Args:
        step: The update just measured.
        point: dev_M, dev_valid_rate (the share of valid actions) and loss (the last one).
        model: The model fitted to every result so far.
        observations: Those results.
        settings: configs/explore/search.json.
    """
    stopping = settings["stopping"]
    if step not in (stopping["play_check_update"], stopping["chance_check_update"]):
        return None
    if point["dev_valid_rate"] < stopping["minimum_valid_rate"]:
        return f"play broke: only {point['dev_valid_rate']:.1%} of actions were valid"
    if not math.isfinite(point["loss"]):
        return "play broke: the training loss is not finite"
    if step == stopping["chance_check_update"]:
        change = point["dev_M"] - settings["training"]["start_dev_M"]
        chance = finish_chance(change, best_predicted_score(model, observations), stopping)
        if chance < stopping["minimum_chance"]:
            return f"only a {chance:.0%} chance of finishing below the best predicted score"
    return None


def stopped_observation(
    config: Config, dev_M: float, seed: int, source: str, settings: dict[str, Any]
) -> ScoreObservation:
    """What a run stopped early tells the model: a guess of its final score, with its spread."""
    stopping = settings["stopping"]
    score = dev_M - settings["training"]["start_dev_M"] + stopping["late_change_mean"]
    return ScoreObservation(config, score, stopping["late_change_sd"], seed, source)


def choose_final(
    space: SearchSpace, observations: Sequence[ScoreObservation], settings: dict[str, Any]
) -> Choice:
    """Choose the config for the H1 test, once, when the search ends.

    Among the configs with enough finished seeds and enough dev games won, take the one with the
    best predicted score. Use it only if the model gives it at least an 80% chance of beating the
    default; otherwise use the default, the one setting that had learned before this search.
    """
    rules = settings["choice"]
    default = Config(**settings["default"])
    eligible = []
    for config in dict.fromkeys(o.config for o in observations):
        runs = finished_runs(observations, config)
        wins = [o.dev_wins for o in runs if o.dev_wins is not None]
        if len(runs) >= rules["minimum_seeds"] and len(wins) == len(runs):
            if np.mean(wins) >= rules["minimum_dev_wins"]:
                eligible.append(config)
    if not eligible:
        reason = (
            f"the default: no searched config has {rules['minimum_seeds']} finished seeds and at "
            f"least {rules['minimum_dev_wins']} dev wins on average"
        )
        return Choice(default, reason, None, 0)
    model = fit_model(space, observations, seed=0)
    mean, _ = model.predict(eligible)
    best = eligible[int(np.argmin(mean))]
    probability = chance_of_beating(model, best, default)
    seeds = len(finished_runs(observations, best))
    if probability < rules["minimum_probability"]:
        reason = (
            f"the default: the best searched config has only a {probability:.0%} chance of "
            f"beating it ({rules['minimum_probability']:.0%} needed)"
        )
        return Choice(default, reason, probability, seeds)
    reason = f"the best predicted score, with a {probability:.0%} chance of beating the default"
    return Choice(best, reason, probability, seeds)


def chance_of_beating(model: ScoreModel, config: Config, other: Config) -> float:
    """The model's chance that a config's true score is lower than another's.

    It uses their joint uncertainty: two nearby configs tend to be good or bad together.
    """
    mean, cov = model.predict([config, other])
    spread = math.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    return float(norm.cdf((mean[1] - mean[0]) / spread))
