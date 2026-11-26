import math
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.dataset import HORIZON_DAYS, TARGET_COLUMN
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    InsufficientHistoryError,
    backtest_portfolio_forecast,
    fixed_weight_volatility,
    forecast_holding_volatility,
    forecast_portfolio,
    portfolio_volatility,
    return_panel,
    trailing_correlation,
)
from portfolio_intel.portfolio import AssetType, Lot

DAYS = [date(2021, 1, 4) + timedelta(days=offset) for offset in range(900)]


def make_prices(columns: list[str], *, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {
        name: 100 * np.exp(np.cumsum(rng.normal(0, 0.012, len(DAYS))))
        for name in columns
    }
    return pd.DataFrame(data, index=DAYS)


def constant_model(volatility: float) -> HarModel:
    """A HAR model that always forecasts ``volatility``."""
    model = HarModel()
    model.coefficients = np.array([math.log(volatility), 0.0, 0.0, 0.0])
    model.smearing_factor = 1.0
    return model


CONSTANT_MODELS = HoldingVolatilityModels(
    stocks=constant_model(0.30), funds=constant_model(0.10)
)


def test_two_equal_uncorrelated_holdings_halve_the_variance() -> None:
    correlation = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"]
    )

    volatility = portfolio_volatility(
        {"A": 0.5, "B": 0.5}, {"A": 0.2, "B": 0.2}, correlation
    )

    assert volatility == pytest.approx(0.2 / math.sqrt(2))


def test_perfectly_correlated_holdings_do_not_diversify() -> None:
    correlation = pd.DataFrame(
        [[1.0, 1.0], [1.0, 1.0]], index=["A", "B"], columns=["A", "B"]
    )

    volatility = portfolio_volatility(
        {"A": 0.5, "B": 0.5}, {"A": 0.2, "B": 0.2}, correlation
    )

    assert volatility == pytest.approx(0.2)


def test_return_panel_has_features_and_a_future_target() -> None:
    panel = return_panel(make_prices(["ABC"]))

    assert not panel[["rv_5", "rv_21", "rv_63"]].isna().any().any()
    assert panel[TARGET_COLUMN].iloc[-HORIZON_DAYS:].isna().all()
    assert panel["trade_date"].iloc[0] == DAYS[63]


def test_funds_use_the_fund_model_and_stocks_the_stock_model() -> None:
    prices = make_prices(["ABC", "120716"])

    forecasts = forecast_holding_volatility(
        CONSTANT_MODELS, prices, fund_codes={"120716"}, as_of=DAYS[-1]
    )

    assert forecasts == pytest.approx({"ABC": 0.30, "120716": 0.10})


def test_too_little_history_raises() -> None:
    prices = make_prices(["ABC"])

    with pytest.raises(InsufficientHistoryError, match="ABC"):
        forecast_holding_volatility(
            CONSTANT_MODELS, prices, fund_codes=set(), as_of=DAYS[30]
        )


def test_forecast_ignores_prices_after_the_forecast_date() -> None:
    prices = make_prices(["ABC", "XYZ"])
    altered = prices.copy()
    altered.iloc[700:] = altered.iloc[700:] * 3
    har = HarModel()
    har.fit(return_panel(prices))
    models = HoldingVolatilityModels(stocks=har, funds=har)
    weights = {"ABC": 0.6, "XYZ": 0.4}

    original = forecast_portfolio(
        models, weights, prices, fund_codes=set(), as_of=DAYS[650]
    )
    with_changed_future = forecast_portfolio(
        models, weights, altered, fund_codes=set(), as_of=DAYS[650]
    )

    assert original == with_changed_future


def test_correlation_needs_enough_common_history() -> None:
    prices = make_prices(["ABC", "XYZ"])
    prices.loc[prices.index < DAYS[880], "XYZ"] = np.nan

    with pytest.raises(InsufficientHistoryError):
        trailing_correlation(prices, as_of=DAYS[-1])


def test_fixed_weight_volatility_of_a_steady_daily_return() -> None:
    # Both holdings gain 1% every day, so the portfolio does too.
    growth = [1.01**offset for offset in range(30)]
    prices = pd.DataFrame({"A": growth, "B": growth}, index=DAYS[:30])

    volatility = fixed_weight_volatility(
        prices, {"A": 0.5, "B": 0.5}, start=DAYS[0], end=DAYS[29]
    )

    assert volatility == pytest.approx(math.log(1.01) * math.sqrt(252))


def test_backtest_forecasts_every_21_days_from_the_first_test_year() -> None:
    prices = make_prices(["ABC", "XYZ"], seed=3)
    lots = [
        Lot(AssetType.EQUITY, "ABC", Decimal(10), Decimal(100), DAYS[0]),
        Lot(AssetType.EQUITY, "XYZ", Decimal(10), Decimal(100), DAYS[400]),
    ]

    backtest = backtest_portfolio_forecast(
        lots,
        prices,
        training_stock_prices=prices,
        training_fund_prices=prices,
        fund_codes=set(),
        first_test_year=2022,
    )

    as_of = list(backtest["as_of"])
    assert as_of[0] == date(2022, 1, 1)
    assert all(day.year >= 2022 for day in as_of)
    assert (backtest[["forecast", "naive", "realized"]] > 0).all().all()
    positions = [DAYS.index(day) for day in as_of if day.year == 2022]
    assert all(
        b - a == HORIZON_DAYS for a, b in zip(positions, positions[1:], strict=False)
    )
