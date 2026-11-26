from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.dataset import TARGET_COLUMN
from portfolio_intel.forecasting.evaluation import (
    combine_predictions,
    mincer_zarnowitz,
    qlike_loss,
    score_by_model,
    walk_forward_folds,
    walk_forward_predictions,
)


def test_qlike_is_zero_for_a_perfect_forecast() -> None:
    realized = np.array([0.2, 0.3])

    loss = qlike_loss(realized.copy(), realized)

    assert loss == pytest.approx(0.0)


def test_qlike_penalizes_under_forecasting_more_than_over_forecasting() -> None:
    realized = np.array([0.2])

    too_low = qlike_loss(realized / 2, realized)
    too_high = qlike_loss(realized * 2, realized)

    assert too_low > too_high > 0


def test_qlike_rejects_non_positive_forecasts() -> None:
    with pytest.raises(ValueError, match="positive"):
        qlike_loss(np.array([0.0]), np.array([0.2]))


def test_mincer_zarnowitz_of_a_perfect_forecast() -> None:
    forecast = np.array([0.1, 0.2, 0.3, 0.4])

    intercept, slope, r_squared = mincer_zarnowitz(forecast, forecast.copy())

    assert (intercept, slope, r_squared) == pytest.approx((0.0, 1.0, 1.0))


def make_trading_days() -> list[date]:
    start = date(2021, 1, 1)
    return [start + timedelta(days=offset) for offset in range(800)]


def test_folds_test_whole_years_and_embargo_the_training_end() -> None:
    days = make_trading_days()

    folds = walk_forward_folds(days, first_test_year=2022, embargo_days=21)

    assert [fold.test_start.year for fold in folds] == [2022, 2023]
    first = folds[0]
    assert first.test_start == date(2022, 1, 1)
    # 21 embargo days between the last training day and the first test day.
    assert days.index(first.test_start) - days.index(first.train_end) == 22


def test_too_little_history_for_the_first_test_year_raises() -> None:
    days = make_trading_days()

    with pytest.raises(ValueError, match="No training days"):
        walk_forward_folds(days, first_test_year=2021)


@dataclass
class RecordingModel:
    """Remembers the latest training date it saw and forecasts a constant."""

    name: str = "Recorder"
    latest_training_dates: list[date] = field(default_factory=list[date])

    def fit(self, train: pd.DataFrame) -> None:
        self.latest_training_dates.append(max(train["trade_date"]))

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        return pd.Series(0.2, index=test.index)


def test_walk_forward_never_trains_on_or_after_the_embargo() -> None:
    days = make_trading_days()
    panel = pd.DataFrame(
        {
            "trade_date": days,
            "symbol": "ABC",
            TARGET_COLUMN: np.linspace(0.15, 0.35, len(days)),
        }
    )
    folds = walk_forward_folds(days, first_test_year=2022)
    model = RecordingModel()

    predictions = walk_forward_predictions(panel, [model], folds)

    assert model.latest_training_dates == [fold.train_end for fold in folds]
    assert predictions["trade_date"].min() == date(2022, 1, 1)
    scores = score_by_model(predictions)
    assert scores[0].model == "Recorder"
    assert scores[0].observations == len(predictions)


def test_combination_averages_the_members_forecasts() -> None:
    day = date(2024, 1, 2)
    predictions = pd.DataFrame(
        {
            "trade_date": [day, day, day],
            "symbol": ["ABC", "ABC", "ABC"],
            "model": ["A", "B", "C"],
            "forecast": [0.2, 0.4, 0.9],
            "realized": [0.3, 0.3, 0.3],
        }
    )

    combined = combine_predictions(predictions, ["A", "B"], name="A + B")

    assert combined.to_dict("records") == [
        {
            "trade_date": day,
            "symbol": "ABC",
            "model": "A + B",
            "forecast": pytest.approx(0.3),
            "realized": 0.3,
        }
    ]
