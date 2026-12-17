"""How E14 picks its next config, when it stops a run early, and what it finally chooses."""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiment_design.search_model import ScoreObservation, fit_model
from experiment_design.search_rules import (
    choose_final,
    finish_chance,
    next_config,
    stop_reason,
    stopped_observation,
)
from experiment_design.search_space import (
    Config,
    SearchSpace,
    distance,
    load_search_settings,
    with_overrides,
)

PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = load_search_settings(PROJECT / "configs/explore/search.json")
SPACE = SearchSpace.from_settings(SETTINGS)
DEFAULT = Config(**SETTINGS["default"])
E12 = [
    ScoreObservation(Config(**run["config"]), run["score"], 0.0, run["seed"], run["run"])
    for run in SETTINGS["prior_runs"]
]
E12_CONFIGS = [o.config for o in E12]
GOOD = Config(move_cost=0.1, learning_rate=3e-5, beta=0.03, temperature=1.15)
OTHER = Config(move_cost=0.15, learning_rate=1.5e-5, beta=0.02, temperature=1.1)


def finished(config: Config, score: float, seed: int, wins: int = 192) -> ScoreObservation:
    return ScoreObservation(config, score, 0.0, seed, f"search-{seed:02d}", wins)


def propose(
    observations: list[ScoreObservation], run_number: int, pending: list[Config] | None = None
) -> Any:
    known = [o.config for o in observations]
    return next_config(
        SPACE, observations, known, pending or [], run_number=run_number, settings=SETTINGS
    )


def test_first_runs_are_the_sobol_points() -> None:
    plan = SPACE.sobol(6, 14)
    seen = list(E12)
    pending: list[Config] = []
    for number, expected in enumerate(plan, start=1):
        proposal = propose(seen, number, pending)
        assert proposal.config == expected and proposal.reason == "start"
        pending.append(proposal.config)


def test_never_proposes_near_a_known_config() -> None:
    rng = np.random.default_rng(0)
    seen = list(E12)
    reasons = set()
    for number in range(1, 13):
        proposal = propose(seen, number)
        reasons.add(proposal.reason)
        if proposal.reason != "repeat":
            assert all(distance(SPACE, proposal.config, o.config) >= 0.10 for o in seen)
        seen.append(finished(proposal.config, float(-0.4 + 0.3 * rng.normal()), number))
    assert reasons == {"start", "improve", "repeat"}


def test_run_9_repeats_the_leader() -> None:
    seen = [*E12, finished(GOOD, -1.2, 1), finished(OTHER, 0.1, 2)]
    proposal = propose(seen, 9)
    assert proposal.reason == "repeat" and proposal.config == GOOD
    assert propose(seen, 8).reason == "improve"
    assert propose(seen, 10).reason == "improve"


def test_the_leader_is_never_an_earlier_experiments_config() -> None:
    proposal = propose([*E12, finished(OTHER, 0.5, 1)], 9)
    assert proposal.reason == "repeat" and proposal.config == OTHER


def test_leader_with_three_seeds_is_not_repeated() -> None:
    seen = [*E12, *(finished(GOOD, -1.2, seed) for seed in (1, 2))]
    assert propose(seen, 9).reason == "repeat"
    assert propose(seen, 9, [GOOD]).reason == "improve"  # the third seed is running
    assert propose([*seen, finished(GOOD, -1.1, 3)], 9).reason == "improve"


def test_pending_configs_push_the_next_one_away() -> None:
    seen = [*E12, finished(GOOD, -1.2, 1), finished(OTHER, 0.1, 2)]
    first = propose(seen, 10).config
    second = propose(seen, 10, [first]).config
    assert distance(SPACE, first, second) >= 0.10


def test_finish_chance_on_e12() -> None:
    chances = [finish_chance(c, -0.74, SETTINGS["stopping"]) for c in (-0.28, 0.95, -0.74, -0.05)]
    assert [chance < 0.10 for chance in chances] == [False, True, False, False]


def test_e12_runs_at_update_40() -> None:
    model = fit_model(SPACE, E12, seed=0)
    stops = [
        stop_reason(40, {"dev_M": 8.84 + change, "dev_valid_rate": 1.0, "loss": 0.01}, model, E12,
                    SETTINGS)
        for change in (-0.28, 0.95, -0.74, -0.05)
    ]  # fmt: skip
    assert [reason is not None for reason in stops] == [False, True, False, False]


def test_stops_at_20_only_when_play_breaks() -> None:
    model = fit_model(SPACE, E12, seed=0)

    def at_20(**point: float) -> str | None:
        return stop_reason(20, {"loss": 0.01, **point}, model, E12, SETTINGS)

    assert at_20(dev_M=8.84, dev_valid_rate=0.94) is not None
    assert at_20(dev_M=10.84, dev_valid_rate=1.0) is None
    assert at_20(dev_M=8.84, dev_valid_rate=1.0, loss=math.nan) is not None


def test_a_stopped_run_is_a_noisier_observation() -> None:
    row = stopped_observation(GOOD, 9.84, 5, "search-05", SETTINGS)
    assert row.score == pytest.approx(9.84 - 8.84 - 0.31) and row.extra_sd == 0.45


def test_choice_needs_two_seeds() -> None:
    choice = choose_final(SPACE, [*E12, finished(GOOD, -2.5, 1)], SETTINGS)
    assert choice.config == DEFAULT and choice.probability is None


def test_choice_needs_enough_wins() -> None:
    seen = [*E12, finished(GOOD, -2.5, 1, wins=186), finished(GOOD, -2.5, 2, wins=186)]
    assert choose_final(SPACE, seen, SETTINGS).config == DEFAULT


def test_choice_falls_back_without_results() -> None:
    assert choose_final(SPACE, E12, SETTINGS).config == DEFAULT
    assert choose_final(SPACE, [], SETTINGS).config == DEFAULT


def test_choice_takes_a_clear_winner() -> None:
    seen = [*E12, finished(GOOD, -1.6, 1), finished(GOOD, -1.6, 2)]
    choice = choose_final(SPACE, seen, SETTINGS)
    assert choice.config == GOOD and choice.seeds == 2
    assert choice.probability is not None and choice.probability >= 0.80


def test_a_single_lucky_run_does_not_hide_a_confirmed_winner() -> None:
    seen = [*E12, finished(GOOD, -1.6, 1), finished(GOOD, -1.6, 2), finished(OTHER, -3.0, 3)]
    assert choose_final(SPACE, seen, SETTINGS).config == GOOD


def test_search_homes_in_on_the_best_setting() -> None:
    # Six made-up bowls with their lowest point anywhere, and little noise (0.05 moves), so a
    # broken rule shows clearly. At the expected noise of 0.3 moves the gain over random choice
    # is small (about 0.1 moves in 210 simulated searches), too small for a quick test.
    quick = with_overrides(SETTINGS, {"search": {"candidates": 512}})
    searched: list[float] = []
    random: list[float] = []
    for surface in range(6):
        rng = np.random.default_rng(surface)
        lowest = 0.1 + 0.8 * rng.random(4)

        def gap(config: Config, lowest: np.ndarray = lowest) -> float:
            return float(np.linalg.norm(SPACE.scale(config) - lowest))

        seen: list[ScoreObservation] = []
        for number in range(1, 19):
            known = [o.config for o in seen]
            config = next_config(SPACE, seen, known, [], run_number=number, settings=quick).config
            score = -1.0 + 2.0 * gap(config) ** 2 + 0.05 * rng.normal()
            seen.append(finished(config, score, number))
        searched.append(min(gap(o.config) for o in seen))
        random.append(min(gap(SPACE.unscale(point)) for point in rng.random((18, 4))))
    assert np.mean(searched) < 0.75 * np.mean(random), (np.mean(searched), np.mean(random))
