from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.optimization.backtest import (
    backtest_allocations,
    fixed_weight_return,
    summarize_backtest,
)
from portfolio_intel.optimization.suggestions import (
    CURRENT_WEIGHTS,
    suggest_allocations,
    turnover,
)
from portfolio_intel.portfolio import AssetType, Lot

NAMES = ["CALM", "MID", "WILD", "OTHER", "EXTRA"]


def make_prices(count: int, *, seed: int = 5) -> pd.DataFrame:
    days = [date(2020, 1, 1) + timedelta(days=offset) for offset in range(count)]
    rng = np.random.default_rng(seed)
    volatilities = [0.005, 0.01, 0.03, 0.012, 0.015]
    return pd.DataFrame(
        {
            name: 100 * np.exp(np.cumsum(rng.normal(0, sigma, count)))
            for name, sigma in zip(NAMES, volatilities, strict=True)
        },
        index=days,
    )


def one_sector_per_holding() -> pd.DataFrame:
    return pd.DataFrame(
        np.eye(len(NAMES)), index=[f"S{n}" for n in NAMES], columns=NAMES
    )


def test_turnover_is_the_share_traded_each_way() -> None:
    assert turnover({"A": 0.7, "B": 0.3}, {"A": 0.4, "B": 0.6}) == pytest.approx(0.3)


def test_fixed_weight_return_weights_each_holdings_growth() -> None:
    prices = pd.DataFrame(
        {"A": [100.0, 110.0], "B": [50.0, 45.0]},
        index=[date(2024, 1, 1), date(2024, 1, 2)],
    )

    result = fixed_weight_return(
        prices, {"A": 0.5, "B": 0.5}, start=date(2024, 1, 1), end=date(2024, 1, 2)
    )

    assert result == pytest.approx(0.5 * 0.10 + 0.5 * -0.10)


def test_every_method_lowers_risk_of_a_concentrated_portfolio() -> None:
    prices = make_prices(400)
    current = {"CALM": 0.05, "MID": 0.05, "WILD": 0.80, "OTHER": 0.05, "EXTRA": 0.05}
    volatility = {"CALM": 0.08, "MID": 0.16, "WILD": 0.48, "OTHER": 0.19, "EXTRA": 0.24}

    result = suggest_allocations(
        current,
        prices,
        holding_volatility=volatility,
        sector_exposures=one_sector_per_holding(),
        bets=[[name] for name in NAMES],
        as_of=prices.index[-1],
    )

    first, *methods = result.allocations
    assert first.method == CURRENT_WEIGHTS
    assert first.turnover == 0.0
    assert any("WILD" in breach for breach in first.limit_breaches)
    assert len(methods) == 4
    for summary in methods:
        assert summary.forecast_volatility < first.forecast_volatility
        assert sum(summary.weights.values()) == pytest.approx(1.0)
        assert sum(summary.risk_contributions.values()) == pytest.approx(1.0)


def test_backtest_compares_every_method_with_current_weights() -> None:
    prices = make_prices(1200)
    lots = [
        Lot(AssetType.EQUITY, name, Decimal(10), Decimal(100), prices.index[0])
        for name in NAMES
    ]

    backtest = backtest_allocations(
        lots,
        prices,
        training_stock_prices=prices,
        training_fund_prices=prices,
        fund_codes=set(),
        sector_exposures=one_sector_per_holding(),
        first_test_year=2022,
    )
    summary = summarize_backtest(backtest)

    assert backtest["as_of"].iloc[0] == date(2022, 1, 1)
    assert set(backtest["method"]) == set(summary.index)
    assert len(summary) == 5
    assert float(summary["volatility_change"][CURRENT_WEIGHTS]) == pytest.approx(0.0)
    volatility = summary["realized_volatility"]
    assert float(volatility["Minimum variance"]) < float(volatility[CURRENT_WEIGHTS])
