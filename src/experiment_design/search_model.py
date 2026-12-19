"""A model of which settings work, learned from the runs finished so far (E14).

The score y of a run is its greedy dev M after 60 updates minus the start's dev M: negative means
the model improved (Eq. E14.1). Runs are few and noisy, so the search does not trust single
scores. It fits a Gaussian process: a smooth curve over the four settings with an uncertainty
that is small near tried configs and large far from them, plus a noise term for how much a
score changes from one training seed to another.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm

from experiment_design.search_space import Config, SearchSpace

# What is believed before any run. The mean score is about -0.3 moves, give or take 0.5.
PRIOR_MEAN, PRIOR_MEAN_SD = -0.3, 0.5
# Log-normal priors as (median, sd of the log): how far settings move the score (moves), over
# what share of a range it changes, and the spread between seeds (moves).
AMPLITUDE_PRIOR = (0.5, 0.5)
LENGTH_PRIOR = (0.5, 0.5)
NOISE_PRIOR = (0.3, 0.4)
# E12 and E13 ran on T4s, so every prediction is for a T4. How far an L4's scores may lie from a T4's
# at the same setting (moves): only rounding differs, so little is expected.
REFERENCE_GPU = "T4"
GPU_OFFSET_SD = 0.2
JITTER = 1e-8  # keeps the covariance matrix invertible when configs repeat


@dataclass(frozen=True)
class ScoreObservation:
    """One run's score.

    extra_sd is 0 for a finished run. A run stopped early has only a guess of its final score, so
    its extra_sd says how uncertain that guess is. source names the run; dev_wins is the number
    of dev games won at the end, when known. gpu is the GPU type the run used.
    """

    config: Config
    score: float
    extra_sd: float
    seed: int
    source: str
    dev_wins: int | None = None
    gpu: str = REFERENCE_GPU


@dataclass(frozen=True)
class ScoreModel:
    """The fitted Gaussian process: the data it has seen and its fitted constants."""

    space: SearchSpace
    points: np.ndarray  # (runs, settings), scaled 0-1
    scores: np.ndarray  # (runs,)
    extra_variance: np.ndarray  # (runs,)
    other_gpu: np.ndarray  # (runs,), 1 for a run on an L4 and 0 for one on a T4
    amplitude: float
    lengths: np.ndarray  # (settings,)
    noise_sd: float

    def predict(self, configs: Sequence[Config]) -> tuple[np.ndarray, np.ndarray]:
        """The mean and covariance of the configs' true scores on a T4, without seed noise."""
        new = np.array([self.space.scale(config) for config in configs])
        mean, cross, solved = self._condition(new)
        return mean, self._kernel(new, new) - cross.T @ solved

    def marginals(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean and standard deviation at many scaled points, without their covariance."""
        mean, cross, solved = self._condition(points)
        own = self.amplitude**2 + PRIOR_MEAN_SD**2
        variance = own - (cross * solved).sum(axis=0)
        return mean, np.sqrt(np.maximum(variance, 0.0))

    def with_pending(self, configs: Sequence[Config]) -> "ScoreModel":
        """The model as if each running config had already scored exactly its prediction.

        This leaves every prediction unchanged but lowers the uncertainty near configs that other
        sessions are running, so a session that chooses now looks elsewhere.
        """
        if not configs:
            return self
        mean, _ = self.predict(configs)
        new = np.array([self.space.scale(config) for config in configs])
        return replace(
            self,
            points=np.vstack([self.points, new]),
            scores=np.concatenate([self.scores, mean]),
            extra_variance=np.concatenate([self.extra_variance, np.zeros(len(configs))]),
            other_gpu=np.concatenate([self.other_gpu, np.zeros(len(configs))]),
        )

    def gpu_offset(self) -> tuple[float, float]:
        """How much higher an L4 scores than a T4 at the same setting: the mean and its sd."""
        if not self.other_gpu.any():
            return 0.0, GPU_OFFSET_SD
        cross = GPU_OFFSET_SD**2 * self.other_gpu
        solved = cho_solve(self._factor(), np.column_stack([self.scores - PRIOR_MEAN, cross]))
        mean, explained = cross @ solved
        return float(mean), float(np.sqrt(GPU_OFFSET_SD**2 - explained))

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # The uncertain overall mean is a constant added to every covariance.
        return matern52(a, b, self.amplitude, self.lengths) + PRIOR_MEAN_SD**2

    def _condition(self, new: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cross = self._kernel(self.points, new)
        if not len(self.points):
            return np.full(len(new), PRIOR_MEAN), cross, cross
        factor = self._factor()
        mean = PRIOR_MEAN + cross.T @ cho_solve(factor, self.scores - PRIOR_MEAN)
        return mean, cross, cho_solve(factor, cross)

    def _factor(self) -> tuple[np.ndarray, bool]:
        matrix = covariance(
            self.points,
            self.extra_variance,
            self.other_gpu,
            self.amplitude,
            self.lengths,
            self.noise_sd,
        )
        factor: tuple[np.ndarray, bool] = cho_factor(matrix, lower=True)
        return factor


def matern52(a: np.ndarray, b: np.ndarray, amplitude: float, lengths: np.ndarray) -> np.ndarray:
    """Eq. E14.3: k(x, x') = a^2 (1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r).

    r is the distance between two configs after dividing each setting by its length scale.
    """
    gaps = (a[:, None, :] - b[None, :, :]) / lengths
    r = np.sqrt((gaps**2).sum(axis=-1))
    root5 = np.sqrt(5.0)
    return amplitude**2 * (1 + root5 * r + 5 * r**2 / 3) * np.exp(-root5 * r)


def covariance(
    points: np.ndarray,
    extra_variance: np.ndarray,
    other_gpu: np.ndarray,
    amplitude: float,
    lengths: np.ndarray,
    noise_sd: float,
) -> np.ndarray:
    """The covariance of the observed scores.

    Eq. E14.4: each score's own variance is noise_sd^2 + extra_sd^2, on top of the kernel.
    Eq. E14.6: all runs on an L4 share one unknown offset, which adds GPU_OFFSET_SD^2 between any
    two of them. A difference common to the L4 runs is then not credited to their settings.
    """
    own = noise_sd**2 + extra_variance + JITTER
    shared = PRIOR_MEAN_SD**2 + GPU_OFFSET_SD**2 * np.outer(other_gpu, other_gpu)
    return matern52(points, points, amplitude, lengths) + shared + np.diag(own)


def fit_model(
    space: SearchSpace, observations: Sequence[ScoreObservation], *, seed: int
) -> ScoreModel:
    """Fit the model's constants to the runs so far (maximum a posteriori).

    With few runs the priors decide most of the fit; with more runs the data takes over.

    Args:
        space: The search space, for scaling.
        observations: Every score so far, earlier experiments included.
        seed: Seeds the optimizer's extra starting points, so a fit can be repeated exactly.
    """
    dims = len(space.dimensions)
    points = np.array([space.scale(o.config) for o in observations]).reshape(-1, dims)
    scores = np.array([o.score for o in observations], dtype=float)
    extra_variance = np.array([o.extra_sd**2 for o in observations], dtype=float)
    other_gpu = np.array([o.gpu != REFERENCE_GPU for o in observations], dtype=float)
    priors = [AMPLITUDE_PRIOR, *[LENGTH_PRIOR] * dims, NOISE_PRIOR]
    centre = np.log([median for median, _ in priors])
    spread = np.array([sd for _, sd in priors])

    def build(log_values: np.ndarray) -> ScoreModel:
        values = np.exp(log_values)
        return ScoreModel(
            space,
            points,
            scores,
            extra_variance,
            other_gpu,
            values[0],
            values[1:-1],
            float(values[-1]),
        )

    def negative_log_posterior(log_values: np.ndarray) -> float:
        values = np.exp(log_values)
        matrix = covariance(points, extra_variance, other_gpu, values[0], values[1:-1], values[-1])
        factor = cho_factor(matrix, lower=True)
        residual = scores - PRIOR_MEAN
        fit = 0.5 * residual @ cho_solve(factor, residual) + np.log(np.diag(factor[0])).sum()
        return float(fit + 0.5 * (((log_values - centre) / spread) ** 2).sum())

    if not observations:
        return build(centre)
    rng = np.random.default_rng(seed)
    starts = [centre, *(centre + spread * rng.normal(size=(4, len(centre))))]
    bounds = list(zip(centre - 4 * spread, centre + 4 * spread, strict=True))
    fits = [
        minimize(negative_log_posterior, start, method="L-BFGS-B", bounds=bounds)
        for start in starts
    ]
    return build(min(fits, key=lambda fit: fit.fun).x)


def expected_improvement(mean: np.ndarray, sd: np.ndarray, best: float) -> np.ndarray:
    """Eq. E14.5: how much lower than `best` a config is expected to score, counting only gains.

    EI = (best - m) Phi(z) + s phi(z) with z = (best - m) / s. It is high where the predicted
    score is low (promising) or uncertain (unexplored).
    """
    gain = best - mean
    z = np.divide(gain, sd, out=np.zeros_like(gain), where=sd > 0)
    value = gain * norm.cdf(z) + sd * norm.pdf(z)
    return np.where(sd > 0, value, np.maximum(gain, 0.0))
