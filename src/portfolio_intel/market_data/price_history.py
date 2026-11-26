"""Build split- and bonus-adjusted closing prices and check for unexplained jumps.

Adjusted prices are statistical inputs (float64 rupees). Exact closing prices
for valuation stay in the raw price table as whole paise.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.money import PAISE_PER_RUPEE

# A one-day move this large is almost always an unadjusted split or bonus.
DEFAULT_JUMP_THRESHOLD = 0.35


class MissingPriceDataError(LookupError):
    """Requested stocks have no rows in the price table."""


@dataclass(frozen=True)
class PriceJump:
    """A one-day adjusted price change larger than the allowed threshold."""

    symbol: str
    trade_date: date
    change: float


def to_close_rupees(price_table: pd.DataFrame, symbols: Sequence[str]) -> pd.DataFrame:
    """Raw closing prices in rupees, one column per symbol and one row per day.

    This is the single boundary where exact paise become float64 statistics.

    Raises:
        MissingPriceDataError: Some symbols never appear in the price table.
    """
    available = set(price_table["symbol"])
    missing_symbols = sorted(set(symbols) - available)
    if missing_symbols:
        raise MissingPriceDataError(f"No NSE prices for: {missing_symbols}")

    selected = price_table[price_table["symbol"].isin(symbols)]
    closes = selected.pivot(index="trade_date", columns="symbol", values="close_paise")
    closes = closes.sort_index().astype("float64") / PAISE_PER_RUPEE
    return closes[list(symbols)]


def adjust_for_corporate_actions(
    closes: pd.DataFrame, actions: Sequence[CorporateAction]
) -> pd.DataFrame:
    """Scale prices before each ex-date so they are comparable with later prices.

    The input frame is not modified.
    """
    adjusted = closes.copy()
    for action in actions:
        if action.symbol not in adjusted.columns:
            continue
        before_ex_date = adjusted.index < action.ex_date
        adjusted.loc[before_ex_date, action.symbol] *= float(action.price_factor)
    return adjusted


def find_unexplained_jumps(
    adjusted_closes: pd.DataFrame, *, threshold: float = DEFAULT_JUMP_THRESHOLD
) -> list[PriceJump]:
    """List moves larger than ``threshold`` left after adjustment.

    Each change is measured between consecutive available closes, so a stock
    that resumes after a trading suspension is also checked across the gap.
    """
    jumps: list[PriceJump] = []
    for symbol in adjusted_closes.columns:
        daily_changes = adjusted_closes[symbol].dropna().pct_change().dropna()
        large_changes = daily_changes[daily_changes.abs() > threshold]
        for trade_date, change in zip(
            large_changes.index.tolist(), large_changes.tolist(), strict=True
        ):
            jumps.append(PriceJump(str(symbol), trade_date, float(change)))
    return jumps
