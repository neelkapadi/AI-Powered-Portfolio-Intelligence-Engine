"""Is one model's forecasting advantage real or luck? (Diebold-Mariano test)

The panel forecasts many stocks on the same day, and those errors are not
independent, so the test is run on one number per day: the cross-sectional
mean loss difference between the two models. Consecutive days' forecasts
cover overlapping 21-day windows, so the variance of that daily series uses
Newey-West weights up to 20 lags.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from portfolio_intel.forecasting.dataset import HORIZON_DAYS
from portfolio_intel.forecasting.evaluation import qlike_losses


@dataclass(frozen=True)
class DieboldMarianoResult:
    """Outcome of comparing two models' QLIKE losses.

    A negative ``mean_difference`` means the first model's losses are lower.
    """

    first_model: str
    second_model: str
    days: int
    mean_difference: float
    statistic: float
    p_value: float


def newey_west_variance(series: NDArray[np.float64], *, lags: int) -> float:
    """Long-run variance of a series' mean, allowing autocorrelation up to ``lags``."""
    centered = series - series.mean()
    count = len(centered)
    variance = float(np.dot(centered, centered)) / count
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        covariance = float(np.dot(centered[lag:], centered[:-lag])) / count
        variance += 2 * weight * covariance
    return variance / count


def diebold_mariano(
    loss_differences: NDArray[np.float64], *, lags: int = HORIZON_DAYS - 1
) -> tuple[float, float]:
    """Test whether the mean of a loss-difference series is zero.

    Returns:
        The test statistic and its two-sided p-value (standard normal).

    Raises:
        ValueError: Fewer observations than lags, or the differences never vary.
    """
    if len(loss_differences) <= lags:
        raise ValueError("Need more observations than Newey-West lags")
    variance = newey_west_variance(loss_differences, lags=lags)
    if variance <= 0:
        raise ValueError("Loss differences have no variation to test")
    statistic = float(loss_differences.mean()) / math.sqrt(variance)
    p_value = math.erfc(abs(statistic) / math.sqrt(2))
    return statistic, p_value


def compare_models(
    predictions: pd.DataFrame, first_model: str, second_model: str
) -> DieboldMarianoResult:
    """Diebold-Mariano test on the daily mean QLIKE difference of two models."""
    rows = predictions[predictions["model"].isin([first_model, second_model])].copy()
    rows["loss"] = qlike_losses(
        rows["forecast"].to_numpy(dtype=np.float64),
        rows["realized"].to_numpy(dtype=np.float64),
    )
    losses = rows.pivot_table(
        index=["trade_date", "symbol"], columns="model", values="loss"
    )
    losses = losses.dropna()
    differences = (
        (losses[first_model] - losses[second_model]).groupby(level="trade_date").mean()
    )
    series = differences.sort_index().to_numpy(dtype=np.float64)
    statistic, p_value = diebold_mariano(series)
    return DieboldMarianoResult(
        first_model=first_model,
        second_model=second_model,
        days=len(series),
        mean_difference=float(series.mean()),
        statistic=statistic,
        p_value=p_value,
    )
