from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from portfolio_intel.forecasting.evaluation import qlike_loss
from portfolio_intel.forecasting.ml_models import (
    gradient_boosting_model,
    mlp_model,
    split_validation_year,
)

START = date(2020, 1, 1)


def make_rows(count: int, *, seed: int) -> pd.DataFrame:
    """Random positive features over about three years, one row per day."""
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(
        {name: rng.uniform(0.05, 0.6, count) for name in FEATURE_COLUMNS}
    )
    rows.insert(0, "trade_date", [START + timedelta(days=d) for d in range(count)])
    return rows


def test_validation_year_is_the_latest_year_of_training() -> None:
    rows = make_rows(1000, seed=1)

    fitting, validation = split_validation_year(rows)

    assert max(fitting["trade_date"]) < min(validation["trade_date"])
    assert max(validation["trade_date"]) == max(rows["trade_date"])
    assert (max(validation["trade_date"]) - min(validation["trade_date"])).days == 364


def test_gradient_boosting_learns_a_threshold_rule() -> None:
    # Volatility doubles when India VIX is above 0.3: a rule a linear model misses.
    def target(rows: pd.DataFrame) -> pd.Series:
        return pd.Series(np.where(rows["india_vix"] > 0.3, 0.4, 0.2), index=rows.index)

    train = make_rows(1200, seed=2)
    train[TARGET_COLUMN] = target(train)
    test = make_rows(300, seed=3)
    model = gradient_boosting_model()

    model.fit(train)
    forecast = model.predict(test, test).to_numpy(dtype=np.float64)

    assert qlike_loss(forecast, target(test).to_numpy(dtype=np.float64)) < 0.01


def test_mlp_beats_a_constant_forecast_on_learnable_data() -> None:
    def target(rows: pd.DataFrame) -> pd.Series:
        return 0.1 + 0.8 * rows["rv_21"]

    train = make_rows(1200, seed=4)
    train[TARGET_COLUMN] = target(train)
    test = make_rows(300, seed=5)
    realized = target(test).to_numpy(dtype=np.float64)
    model = mlp_model()

    model.fit(train)
    forecast = model.predict(test, test).to_numpy(dtype=np.float64)
    constant = np.full(len(test), float(train[TARGET_COLUMN].mean()))

    assert qlike_loss(forecast, realized) < qlike_loss(constant, realized) / 5


def test_predicting_before_fitting_raises() -> None:
    rows = make_rows(10, seed=6)

    with pytest.raises(RuntimeError, match="must be fitted"):
        gradient_boosting_model().predict(rows, rows)
