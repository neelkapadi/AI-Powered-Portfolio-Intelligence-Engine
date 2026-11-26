from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from portfolio_intel.analytics.performance import (
    MissingHistoryError,
    growth_index,
    investor_cash_flows,
    portfolio_value_history,
    purchase_cash_flows,
    time_weighted_returns,
    xirr,
)
from portfolio_intel.portfolio import AssetType, Lot

DAY_1, DAY_2, DAY_3 = date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)


def make_lot(quantity: str, price: str, purchase_date: date) -> Lot:
    return Lot(
        AssetType.EQUITY, "ABC", Decimal(quantity), Decimal(price), purchase_date
    )


def make_prices(closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"ABC": closes}, index=[DAY_1, DAY_2, DAY_3])


def test_value_history_counts_each_lot_from_its_purchase_day() -> None:
    lots = [make_lot("10", "100", DAY_1), make_lot("10", "110", DAY_2)]

    values = portfolio_value_history(lots, make_prices([100.0, 110.0, 121.0]))

    assert values.tolist() == [1000.0, 2200.0, 2420.0]


def test_second_purchase_is_a_cash_flow_not_a_gain() -> None:
    # The price rises 10% a day. The second lot doubles the value on day 2,
    # but the time-weighted return must still be exactly 10% each day.
    lots = [make_lot("10", "100", DAY_1), make_lot("10", "110", DAY_2)]
    values = portfolio_value_history(lots, make_prices([100.0, 110.0, 121.0]))
    flows = purchase_cash_flows(lots, values.index)

    returns = time_weighted_returns(values, flows)

    assert returns.tolist() == pytest.approx([0.10, 0.10])


def test_purchase_on_a_holiday_counts_from_the_next_trading_day() -> None:
    holiday = date(2023, 12, 31)
    lots = [make_lot("10", "100", holiday)]
    trading_days = pd.Index([DAY_1, DAY_2])

    flows = purchase_cash_flows(lots, trading_days)

    assert flows.tolist() == [1000.0, 0.0]


def test_missing_price_on_a_held_day_raises() -> None:
    lots = [make_lot("10", "100", DAY_1)]
    prices = make_prices([100.0, float("nan"), 121.0])

    with pytest.raises(MissingHistoryError, match="ABC on 2024-01-02"):
        portfolio_value_history(lots, prices)


def test_growth_index_starts_at_one() -> None:
    returns = pd.Series([0.10, -0.10], index=[DAY_2, DAY_3])

    growth = growth_index(returns, start=DAY_1)

    assert growth.tolist() == pytest.approx([1.0, 1.1, 0.99])


def test_xirr_is_ten_percent_when_100_grows_to_110_in_a_year() -> None:
    flows = [(date(2023, 1, 1), -100.0), (date(2024, 1, 1), 110.0)]

    rate = xirr(flows)

    assert rate == pytest.approx(0.10, abs=1e-8)


def test_xirr_handles_a_loss() -> None:
    flows = [(date(2023, 1, 1), -100.0), (date(2024, 1, 1), 80.0)]

    rate = xirr(flows)

    assert rate == pytest.approx(-0.20, abs=1e-8)


def test_xirr_needs_money_in_and_out() -> None:
    with pytest.raises(ValueError, match="outflow and one inflow"):
        xirr([(date(2023, 1, 1), -100.0), (date(2024, 1, 1), -10.0)])


def test_investor_cash_flows_are_purchases_out_and_value_in() -> None:
    lots = [make_lot("10", "100.5", DAY_1)]

    flows = investor_cash_flows(lots, current_value_inr=Decimal("1200"), as_of=DAY_3)

    assert flows == [(DAY_1, -1005.0), (DAY_3, 1200.0)]


def test_growth_index_rejects_a_start_after_the_first_return() -> None:
    returns = pd.Series([0.10, -0.10], index=[DAY_2, DAY_3])

    with pytest.raises(ValueError, match="must precede"):
        growth_index(returns, start=DAY_3)
