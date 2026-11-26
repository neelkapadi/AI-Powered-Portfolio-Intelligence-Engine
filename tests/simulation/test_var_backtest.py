import math
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.portfolio import AssetType, Lot
from portfolio_intel.simulation.var_backtest import backtest_value_at_risk, kupiec_test


def test_breaches_at_the_expected_rate_are_accepted() -> None:
    result = kupiec_test(5, 100, expected_rate=0.05)

    assert result.statistic == pytest.approx(0.0)
    assert result.p_value == pytest.approx(1.0)


def test_four_times_too_many_breaches_are_rejected() -> None:
    result = kupiec_test(20, 100, expected_rate=0.05)

    assert result.breach_rate == 0.20
    assert result.p_value < 0.001


def test_no_breaches_uses_only_the_miss_term() -> None:
    # Statistic = -2 x 100 x ln(0.99) when nothing breached a 99% VaR.
    result = kupiec_test(0, 100, expected_rate=0.01)

    assert result.statistic == pytest.approx(-200 * math.log(0.99))


@pytest.mark.parametrize(("breaches", "observations"), [(5, 0), (-1, 10), (11, 10)])
def test_impossible_counts_raise(breaches: int, observations: int) -> None:
    with pytest.raises(ValueError):
        kupiec_test(breaches, observations, expected_rate=0.05)


def test_backtest_produces_monthly_forecasts_from_the_test_year() -> None:
    days = [date(2020, 1, 1) + timedelta(days=offset) for offset in range(1100)]
    rng = np.random.default_rng(6)
    prices = pd.DataFrame(
        {
            name: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
            for name in ("ABC", "XYZ")
        },
        index=days,
    )
    lots = [
        Lot(AssetType.EQUITY, "ABC", Decimal(10), Decimal(100), days[0]),
        Lot(AssetType.EQUITY, "XYZ", Decimal(10), Decimal(100), days[0]),
    ]

    backtest = backtest_value_at_risk(
        lots,
        prices,
        training_stock_prices=prices,
        training_fund_prices=prices,
        fund_codes=set(),
        first_test_year=2022,
        paths=1000,
    )

    assert backtest["as_of"].iloc[0] == date(2022, 1, 1)
    assert (backtest["var_99"] >= backtest["var_95"]).all()
    expected = backtest["realized_return"] < -backtest["var_95"]
    assert backtest["breach_95"].tolist() == expected.tolist()
