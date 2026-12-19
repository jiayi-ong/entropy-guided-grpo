"""The four settings E14's automatic search tunes, and how far apart two configs are.

Every setting is scaled to 0-1 over its range, on a log scale where the range spans a factor of
ten. The search model and the rule "never try nearly the same config twice" both measure
distance on this scale, so a step of 0.1 means a tenth of the range in any setting.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from integration.artifacts import load_json


@dataclass(frozen=True)
class Config:
    """One choice of the four settings. Everything else in a run is fixed.

    move_cost is c in arm B's reward R = 1[win] - c M, beta is the KL weight, and temperature is
    the sampling temperature in training. Evaluation is always greedy.
    """

    move_cost: float
    learning_rate: float
    beta: float
    temperature: float

    def rounded(self) -> "Config":
        """The same config at 3 significant digits, so names and tables show the exact values."""
        return Config(**{name: float(f"{value:.3g}") for name, value in asdict(self).items()})


@dataclass(frozen=True)
class Dimension:
    """One setting's range. log says whether equal steps are equal ratios."""

    name: str
    low: float
    high: float
    log: bool


@dataclass(frozen=True)
class SearchSpace:
    """The ranges of the four settings, in the order of Config's fields."""

    dimensions: tuple[Dimension, ...]

    @staticmethod
    def from_settings(settings: dict[str, Any]) -> "SearchSpace":
        """Build the space from the "space" section of configs/experiments/search.json."""
        return SearchSpace(
            tuple(Dimension(name, **spec) for name, spec in settings["space"].items())
        )

    def scale(self, config: Config) -> np.ndarray:
        """Map a config to 0-1 per setting.

        A value outside its range maps outside 0-1. That is intended: E12 tried a move cost of
        0.01, below the range, and its results still inform the model.
        """
        point = []
        for d in self.dimensions:
            value = getattr(config, d.name)
            if d.log:
                point.append(math.log(value / d.low) / math.log(d.high / d.low))
            else:
                point.append((value - d.low) / (d.high - d.low))
        return np.array(point)

    def unscale(self, point: np.ndarray) -> Config:
        """The inverse of `scale`."""
        values = {}
        for d, x in zip(self.dimensions, point, strict=True):
            if d.log:
                values[d.name] = float(d.low * (d.high / d.low) ** x)
            else:
                values[d.name] = float(d.low + x * (d.high - d.low))
        return Config(**values)

    def sobol(self, count: int, seed: int) -> list[Config]:
        """The first configs of a fixed, evenly spread (scrambled Sobol) sequence."""
        sampler = qmc.Sobol(d=len(self.dimensions), scramble=True, rng=seed)
        # Sobol points are balanced in blocks of a power of two; draw a whole block, then cut.
        points = sampler.random_base2(max(1, math.ceil(math.log2(count))))[:count]
        return [self.unscale(point).rounded() for point in points]


def distance(space: SearchSpace, a: Config, b: Config) -> float:
    """The straight-line distance between two configs on the 0-1 scale."""
    return float(np.linalg.norm(space.scale(a) - space.scale(b)))


def load_search_settings(path: Path) -> dict[str, Any]:
    """Read the search's settings (configs/experiments/search.json)."""
    settings: dict[str, Any] = load_json(path)
    return settings


def with_overrides(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """A copy of nested settings with some values replaced, for the smoke runs.

    Raises:
        KeyError: If a change names a setting that does not exist.
    """
    merged = dict(base)
    for name, value in changes.items():
        if name not in base:
            raise KeyError(f"{name!r} is not a setting.")
        nested = isinstance(value, dict) and isinstance(base[name], dict)
        merged[name] = with_overrides(base[name], value) if nested else value
    return merged
