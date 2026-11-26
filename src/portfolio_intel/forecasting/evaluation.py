"""Walk-forward evaluation of volatility forecasts.

Models are trained on all years before a test year and scored on that year,
then the window rolls forward. Because each training target looks 21 trading
days ahead, training stops 21 trading days before the test year starts (an
embargo), so no training target overlaps the test period.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from portfolio_intel.forecasting.baselines import VolatilityModel
from portfolio_intel.forecasting.dataset import HORIZON_DAYS, TARGET_COLUMN


@dataclass(frozen=True)
class Fold:
    """One walk-forward step: train up to ``train_end``, test one calendar year."""

    train_end: date
    test_start: date
    test_end: date


@dataclass(frozen=True)
class ForecastScore:
    """Accuracy of one model's forecasts.

    Attributes:
        qlike: Mean QLIKE loss on variances; 0 is perfect, and under-forecasting
            risk is penalized more than over-forecasting.
        rmse: Root mean squared error of annualized volatility.
        mz_intercept: Mincer-Zarnowitz intercept; 0 for unbiased forecasts.
        mz_slope: Mincer-Zarnowitz slope; 1 for unbiased forecasts.
        mz_r_squared: Share of realized volatility's variation the forecast explains.
    """

    model: str
    observations: int
    qlike: float
    rmse: float
    mz_intercept: float
    mz_slope: float
    mz_r_squared: float


def qlike_losses(
    forecast_volatility: NDArray[np.float64], realized_volatility: NDArray[np.float64]
) -> NDArray[np.float64]:
    """QLIKE loss per forecast on variances: ratio - ln(ratio) - 1, ratio = realized / forecast.

    Raises:
        ValueError: A forecast is zero or negative.
    """
    if (forecast_volatility <= 0).any():
        raise ValueError("Forecast volatilities must be positive")
    ratio = realized_volatility**2 / forecast_volatility**2
    return np.asarray(ratio - np.log(ratio) - 1, dtype=np.float64)


def qlike_loss(
    forecast_volatility: NDArray[np.float64], realized_volatility: NDArray[np.float64]
) -> float:
    """Mean QLIKE loss; 0 is perfect, and under-forecasting costs more than over-forecasting."""
    return float(np.mean(qlike_losses(forecast_volatility, realized_volatility)))


def mincer_zarnowitz(
    forecast_volatility: NDArray[np.float64], realized_volatility: NDArray[np.float64]
) -> tuple[float, float, float]:
    """Regress realized on forecast volatility; returns intercept, slope and R²."""
    design = np.column_stack([np.ones(len(forecast_volatility)), forecast_volatility])
    intercept, slope = np.linalg.lstsq(design, realized_volatility, rcond=None)[0]
    fitted = design @ np.array([intercept, slope])
    residual_sum = float(np.sum((realized_volatility - fitted) ** 2))
    total_sum = float(np.sum((realized_volatility - realized_volatility.mean()) ** 2))
    return float(intercept), float(slope), 1 - residual_sum / total_sum


def score_forecasts(
    model: str,
    forecast_volatility: NDArray[np.float64],
    realized_volatility: NDArray[np.float64],
) -> ForecastScore:
    """All accuracy measures for one model's forecasts."""
    intercept, slope, r_squared = mincer_zarnowitz(
        forecast_volatility, realized_volatility
    )
    return ForecastScore(
        model=model,
        observations=len(forecast_volatility),
        qlike=qlike_loss(forecast_volatility, realized_volatility),
        rmse=float(np.sqrt(np.mean((forecast_volatility - realized_volatility) ** 2))),
        mz_intercept=intercept,
        mz_slope=slope,
        mz_r_squared=r_squared,
    )


def walk_forward_folds(
    trading_days: Sequence[date],
    *,
    first_test_year: int,
    embargo_days: int = HORIZON_DAYS,
) -> list[Fold]:
    """One fold per calendar year from ``first_test_year`` to the last year with data.

    Training ends ``embargo_days`` trading days before the test year begins, so
    the last training target (which looks that far ahead) ends before testing.

    Raises:
        ValueError: There are not enough trading days before the first test year.
    """
    days = sorted(trading_days)
    folds: list[Fold] = []
    for year in range(first_test_year, days[-1].year + 1):
        test_days = [day for day in days if day.year == year]
        if not test_days:
            continue
        first_test_position = days.index(test_days[0])
        train_end_position = first_test_position - embargo_days - 1
        if train_end_position < 0:
            raise ValueError(f"No training days before {year} after the embargo")
        folds.append(Fold(days[train_end_position], test_days[0], test_days[-1]))
    return folds


def walk_forward_predictions(
    panel: pd.DataFrame, models: Sequence[VolatilityModel], folds: Sequence[Fold]
) -> pd.DataFrame:
    """Out-of-sample forecasts of every model for every test row with a known target.

    Returns:
        Long table: trade_date, symbol, model, forecast, realized.
    """
    results: list[pd.DataFrame] = []
    for fold in folds:
        train = panel[panel["trade_date"] <= fold.train_end].dropna(
            subset=[TARGET_COLUMN]
        )
        in_test = (panel["trade_date"] >= fold.test_start) & (
            panel["trade_date"] <= fold.test_end
        )
        test = panel[in_test].dropna(subset=[TARGET_COLUMN])
        history = panel[panel["trade_date"] <= fold.test_end]
        for model in models:
            model.fit(train)
            forecast = model.predict(test, history)
            results.append(
                pd.DataFrame(
                    {
                        "trade_date": test["trade_date"],
                        "symbol": test["symbol"],
                        "model": model.name,
                        "forecast": forecast,
                        "realized": test[TARGET_COLUMN],
                    }
                )
            )
    return pd.concat(results, ignore_index=True).dropna(subset=["forecast"])


def score_by_model(predictions: pd.DataFrame) -> list[ForecastScore]:
    """Accuracy of each model over all test rows, best (lowest QLIKE) first."""
    scores = [
        score_forecasts(
            str(model),
            rows["forecast"].to_numpy(dtype=np.float64),
            rows["realized"].to_numpy(dtype=np.float64),
        )
        for model, rows in predictions.groupby("model")
    ]
    return sorted(scores, key=lambda score: score.qlike)


def combine_predictions(
    predictions: pd.DataFrame, members: Sequence[str], *, name: str
) -> pd.DataFrame:
    """Equal-weight average of several models' out-of-sample forecasts.

    Averaging forecasts already made out of sample is equivalent to refitting
    the members together, without fitting any model twice. Only rows every
    member forecast are combined.
    """
    selected = predictions[predictions["model"].isin(members)]
    pivoted = selected.pivot_table(
        index=["trade_date", "symbol"], columns="model", values="forecast"
    ).dropna()
    realized = selected.groupby(["trade_date", "symbol"])["realized"].first()
    combined = pd.DataFrame(
        {
            "model": name,
            "forecast": pivoted.mean(axis=1),
            "realized": realized.reindex(pivoted.index),
        }
    ).reset_index()
    return combined[["trade_date", "symbol", "model", "forecast", "realized"]]
