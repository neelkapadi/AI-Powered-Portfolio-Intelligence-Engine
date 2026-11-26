"""Portfolio value over time and the returns earned on it.

Two return measures answer different questions:

* Time-weighted return (TWR) measures how well the holdings performed,
  ignoring when money was added. Each purchase is a cash flow, not a gain.
* XIRR (money-weighted) measures the investor's own experience, including the
  timing of each purchase.

Values and returns here are float64 statistics (AGENTS.md section 11.1).
"""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

import pandas as pd

from portfolio_intel.portfolio import Lot

XIRR_DAYS_PER_YEAR = 365.0
XIRR_RATE_BOUNDS = (-0.99, 100.0)
XIRR_TOLERANCE = 1e-10
XIRR_MAX_ITERATIONS = 200


class MissingHistoryError(LookupError):
    """A holding has no price on a day the portfolio held it."""


def portfolio_value_history(lots: Sequence[Lot], prices: pd.DataFrame) -> pd.Series:
    """Daily value of everything held, from the first purchase onward.

    ``prices`` has one column per identifier (split-adjusted closes and NAVs),
    indexed by trading date. Quantities are as held today, so multiplying them
    by adjusted prices gives correct historical values. A lot counts from the
    first trading day on or after its purchase date.

    Raises:
        MissingHistoryError: A price is missing for an identifier or a day on
            which it was held.
    """
    missing_columns = sorted({lot.identifier for lot in lots} - set(prices.columns))
    if missing_columns:
        raise MissingHistoryError(f"No price history for: {missing_columns}")

    first_purchase = min(lot.purchase_date for lot in lots)
    trading_days = prices.index[prices.index >= first_purchase]
    values = pd.Series(0.0, index=trading_days)
    for lot in lots:
        held_days = trading_days[trading_days >= lot.purchase_date]
        lot_prices = prices.loc[held_days, lot.identifier]
        if lot_prices.isna().any():
            gap_day = lot_prices[lot_prices.isna()].index[0]
            raise MissingHistoryError(f"No price for {lot.identifier} on {gap_day}")
        values.loc[held_days] += float(lot.quantity) * lot_prices
    return values


def purchase_cash_flows(lots: Sequence[Lot], trading_days: pd.Index) -> pd.Series:
    """Money added on each trading day, at purchase prices (float64 rupees).

    A purchase on a holiday is booked on the next trading day, matching when
    the lot starts to count in ``portfolio_value_history``.
    """
    flows = pd.Series(0.0, index=trading_days)
    for lot in lots:
        booking_days = trading_days[trading_days >= lot.purchase_date]
        if len(booking_days) == 0:
            continue
        flows.loc[booking_days[0]] += float(lot.quantity * lot.purchase_price_inr)
    return flows


def time_weighted_returns(values: pd.Series, cash_flows: pd.Series) -> pd.Series:
    """Daily returns with each day's added money removed from that day's gain.

    return_t = (value_t - added_t) / value_(t-1) - 1. The first day has no
    previous value, so returns start on the second day.
    """
    added = cash_flows.reindex(values.index, fill_value=0.0)
    returns = (values - added) / values.shift(1) - 1
    return returns.iloc[1:]


def growth_index(daily_returns: pd.Series, *, start: date) -> pd.Series:
    """Value of one rupee invested on ``start``, compounded through the returns.

    The index is exactly 1.0 on ``start``, so growth rates cover the full period.

    Raises:
        ValueError: ``start`` is not before the first return, which would
            silently mis-scale the index.
    """
    if len(daily_returns) and start >= daily_returns.index[0]:
        raise ValueError(
            f"Start {start} must precede the first return on {daily_returns.index[0]}"
        )
    compounded = (1 + daily_returns).cumprod()
    starting_point = pd.Series([1.0], index=[start])
    return pd.concat([starting_point, compounded])


def investor_cash_flows(
    lots: Sequence[Lot], *, current_value_inr: Decimal, as_of: date
) -> list[tuple[date, float]]:
    """Purchases as outflows and today's value as one inflow, for XIRR.

    This is the boundary where exact rupee amounts become float64 for the
    rate calculation.
    """
    flows = [
        (lot.purchase_date, -float(lot.quantity * lot.purchase_price_inr))
        for lot in lots
    ]
    flows.append((as_of, float(current_value_inr)))
    return flows


def net_present_value(cash_flows: Sequence[tuple[date, float]], rate: float) -> float:
    """Value at the first cash flow date of all flows discounted at ``rate``."""
    start = min(flow_date for flow_date, _ in cash_flows)
    return sum(
        amount / (1 + rate) ** ((flow_date - start).days / XIRR_DAYS_PER_YEAR)
        for flow_date, amount in cash_flows
    )


def xirr(cash_flows: Sequence[tuple[date, float]]) -> float:
    """Annual rate at which the cash flows have zero net present value.

    Solved by bisection, which always converges once the root is bracketed.

    Raises:
        ValueError: The flows lack an outflow or an inflow, or no rate between
            -99% and +10,000% a year balances them.
    """
    amounts = [amount for _, amount in cash_flows]
    if not any(amount < 0 for amount in amounts) or not any(
        amount > 0 for amount in amounts
    ):
        raise ValueError("XIRR needs at least one outflow and one inflow")

    low, high = XIRR_RATE_BOUNDS
    value_at_low = net_present_value(cash_flows, low)
    if value_at_low * net_present_value(cash_flows, high) > 0:
        raise ValueError("No annual rate in range balances these cash flows")

    # Halve the bracket until it is narrower than the tolerance.
    for _ in range(XIRR_MAX_ITERATIONS):
        middle = (low + high) / 2
        value_at_middle = net_present_value(cash_flows, middle)
        if value_at_low * value_at_middle <= 0:
            high = middle
        else:
            low, value_at_low = middle, value_at_middle
        if high - low < XIRR_TOLERANCE:
            break
    return (low + high) / 2
