"""The Gaussian process E14 uses to predict a setting's score from the runs so far."""

from pathlib import Path

import numpy as np
import pytest

from experiment_design.search_model import (
    ScoreObservation,
    expected_improvement,
    fit_model,
)
from experiment_design.search_space import Config, SearchSpace, load_search_settings

PROJECT = Path(__file__).resolve().parents[1]
SPACE = SearchSpace.from_settings(load_search_settings(PROJECT / "configs/experiments/search.json"))
CENTRE = SPACE.unscale(np.full(4, 0.5))
CORNER = SPACE.unscale(np.array([1.0, 1.0, 1.0, 1.0]))


def seen(
    config: Config, score: float, *, extra_sd: float = 0.0, seed: int = 0, gpu: str = "T4"
) -> ScoreObservation:
    return ScoreObservation(config, score, extra_sd, seed, "test", gpu=gpu)


def test_recovers_a_smooth_function() -> None:
    rng = np.random.default_rng(0)
    train, new = rng.random((40, 4)), rng.random((20, 4)) * 0.8 + 0.1

    def truth(points: np.ndarray) -> np.ndarray:
        return 0.5 * (points[:, 0] - 0.3) ** 2

    rows = [seen(SPACE.unscale(p), y) for p, y in zip(train, truth(train), strict=True)]
    mean, _ = fit_model(SPACE, rows, seed=0).predict([SPACE.unscale(p) for p in new])
    assert np.abs(mean - truth(new)).mean() < 0.05


def test_uncertainty_grows_away_from_data() -> None:
    _, cov = fit_model(SPACE, [seen(CENTRE, -0.5)], seed=0).predict([CENTRE, CORNER])
    assert cov[1, 1] > 1.5 * cov[0, 0]


def test_extra_sd_weakens_an_observation() -> None:
    others = [seen(CORNER, 0.0)]
    strong, _ = fit_model(SPACE, [*others, seen(CENTRE, -2.0)], seed=0).predict([CENTRE])
    weak, _ = fit_model(SPACE, [*others, seen(CENTRE, -2.0, extra_sd=0.45)], seed=0).predict(
        [CENTRE]
    )
    assert strong[0] < weak[0] < 0


def test_a_shift_of_the_other_gpu_is_not_credited_to_the_settings() -> None:
    # Every setting is equally good; runs on an L4 just score 0.4 lower. The settings tried on the
    # L4 must look less good when the model knows which GPU they ran on.
    configs = SPACE.sobol(16, 5)
    shift = [0.0, -0.4] * 8
    blind = [seen(c, -0.3 + s) for c, s in zip(configs, shift, strict=True)]
    told = [seen(c, -0.3 + s, gpu="L4" if s else "T4") for c, s in zip(configs, shift, strict=True)]
    on_l4 = configs[1::2]
    unaware = fit_model(SPACE, blind, seed=0).predict(on_l4)[0].mean()
    model = fit_model(SPACE, told, seed=0)
    assert model.predict(on_l4)[0].mean() > unaware + 0.1
    mean, sd = model.gpu_offset()
    assert -0.45 < mean < -0.15 and 0 < sd < 0.2


def test_the_gpu_offset_is_unknown_without_runs_on_the_other_gpu() -> None:
    assert fit_model(SPACE, [seen(CENTRE, -0.5)], seed=0).gpu_offset() == (0.0, 0.2)


def test_repeats_inform_the_noise() -> None:
    rng = np.random.default_rng(1)
    configs = SPACE.sobol(3, 3)

    def noise(true_sd: float) -> float:
        rows = [seen(c, -0.3 + true_sd * rng.normal(), seed=s) for c in configs for s in range(4)]
        return fit_model(SPACE, rows, seed=0).noise_sd

    assert noise(0.1) < noise(0.6)


def test_pending_lowers_expected_improvement_nearby() -> None:
    rows = [seen(CORNER, 0.2), seen(SPACE.unscale(np.zeros(4)), 0.1)]
    model = fit_model(SPACE, rows, seed=0)

    def improvement(of_model: object) -> float:
        mean, cov = of_model.predict([CENTRE])  # type: ignore[attr-defined]
        return float(expected_improvement(mean, np.sqrt(np.diag(cov)), -0.3)[0])

    assert improvement(model.with_pending([CENTRE])) < 0.7 * improvement(model)


def test_pending_keeps_the_prediction() -> None:
    model = fit_model(SPACE, [seen(CORNER, 0.2)], seed=0)
    before, _ = model.predict([CENTRE])
    after, _ = model.with_pending([CENTRE]).predict([CENTRE])
    assert after[0] == pytest.approx(before[0], abs=1e-6)


def test_expected_improvement_matches_hand_value() -> None:
    value = expected_improvement(np.array([0.0, 0.5]), np.array([1.0, 0.0]), 0.0)
    assert value[0] == pytest.approx(0.39894, abs=1e-5)
    assert value[1] == 0


def test_no_observations_returns_the_prior() -> None:
    mean, cov = fit_model(SPACE, [], seed=0).predict([CENTRE])
    assert mean[0] == pytest.approx(-0.3)
    assert cov[0, 0] > 0
