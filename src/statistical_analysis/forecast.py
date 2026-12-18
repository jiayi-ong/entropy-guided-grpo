"""Three simple models that forecast a training curve from a few early points (E6).

E6 fits each model to the measurements at early steps, forecasts a later step that was
not used for fitting, and compares the forecast with the measured value. Steps are
optimizer steps; values are a metric such as dev success rate.

- Eq. E6.1, constant: the value stays where it was last seen.
- Eq. E6.2, log-linear: v(t) = c + s * ln t.
- Eq. E6.3, ceiling power law: v(t) = ceiling - a * (t + offset)^(-b). The gap to a known
  ceiling (for example success rate 1) shrinks as a power of time. The offset is fixed,
  not fitted, so that three points do not exactly fit three free parameters.
"""

import numpy as np


def constant_forecast(steps: np.ndarray, values: np.ndarray, target_step: float) -> float:
    """Eq. E6.1: the value at the latest observed step."""
    return float(values[np.argmax(steps)])


def log_linear_forecast(steps: np.ndarray, values: np.ndarray, target_step: float) -> float:
    """Eq. E6.2: least squares of value on ln(step), evaluated at target_step."""
    slope, intercept = np.polyfit(np.log(steps), values, 1)
    return float(intercept + slope * np.log(target_step))


def _power_law_fit(
    steps: np.ndarray, values: np.ndarray, ceiling: float, offset: float
) -> tuple[float, float]:
    """Least squares of ln(ceiling - v) on ln(t + offset); returns (slope, intercept)."""
    if np.any(values >= ceiling):
        raise ValueError("Every value must be below the ceiling to fit ln(ceiling - v).")
    slope, intercept = np.polyfit(np.log(steps + offset), np.log(ceiling - values), 1)
    return float(slope), float(intercept)


def ceiling_power_law_forecast(
    steps: np.ndarray,
    values: np.ndarray,
    target_step: float,
    *,
    ceiling: float,
    offset: float = 1.0,
) -> float:
    """Eq. E6.3: fit ln(ceiling - v) = ln a - b ln(t + offset), then forecast.

    Raises:
        ValueError: If any value is at or above the ceiling.
    """
    slope, intercept = _power_law_fit(steps, values, ceiling, offset)
    return float(ceiling - np.exp(intercept + slope * np.log(target_step + offset)))


def power_law_exponent(
    steps: np.ndarray, values: np.ndarray, *, ceiling: float, offset: float = 1.0
) -> float:
    """The fitted exponent b of Eq. E6.3 (E6 refits it with one point dropped to see if it is stable)."""
    slope, _ = _power_law_fit(steps, values, ceiling, offset)
    return -slope
