"""Build the forecasting panel: one row per stock per trading day.

Each row holds features known at the close of day t and the target, realized
volatility over the next 21 trading days. Pooling many stocks gives the models
far more examples than any one stock's history.
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import log_returns
from portfolio_intel.forecasting.features import (
    ewma_volatility,
    forward_realized_volatility,
    garman_klass_volatility,
    largest_recent_move,
    parkinson_volatility,
    realized_volatility,
)
from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.market_data.indices import select_index_closes
from portfolio_intel.market_data.price_history import (
    adjust_for_corporate_actions,
    to_price_rupees,
)
from portfolio_intel.portfolio import AssetType, load_portfolio

HORIZON_DAYS = 21
TARGET_COLUMN = "target_volatility"
FEATURE_COLUMNS = (
    "rv_5",
    "rv_21",
    "rv_63",
    "parkinson_21",
    "garman_klass_21",
    "ewma_volatility",
    "largest_move_5",
    "india_vix",
    "nifty_rv_21",
)


def stock_features(
    adjusted_close: pd.Series,
    raw_open: pd.Series,
    raw_high: pd.Series,
    raw_low: pd.Series,
    raw_close: pd.Series,
) -> pd.DataFrame:
    """Stock-level features and target for one stock, indexed by trading date."""
    returns = log_returns(adjusted_close)
    return pd.DataFrame(
        {
            "log_return": returns,
            "rv_5": realized_volatility(returns, window_days=5),
            "rv_21": realized_volatility(returns, window_days=21),
            "rv_63": realized_volatility(returns, window_days=63),
            "parkinson_21": parkinson_volatility(raw_high, raw_low, window_days=21),
            "garman_klass_21": garman_klass_volatility(
                raw_open, raw_high, raw_low, raw_close, window_days=21
            ),
            "ewma_volatility": ewma_volatility(returns),
            "largest_move_5": largest_recent_move(returns, window_days=5),
            TARGET_COLUMN: forward_realized_volatility(
                returns, horizon_days=HORIZON_DAYS
            ),
        }
    ).dropna(subset=["log_return"])


def market_features(index_table: pd.DataFrame) -> pd.DataFrame:
    """Market-wide features: India VIX (as a fraction) and Nifty 50 realized volatility."""
    levels = select_index_closes(index_table, ["India VIX", "Nifty 50"])
    nifty_returns = log_returns(levels["Nifty 50"])
    return pd.DataFrame(
        {
            "india_vix": levels["India VIX"] / 100,
            "nifty_rv_21": realized_volatility(nifty_returns, window_days=21),
        }
    )


def build_panel(
    price_table: pd.DataFrame,
    index_table: pd.DataFrame,
    *,
    symbols: Sequence[str],
    corporate_actions: Sequence[CorporateAction],
) -> pd.DataFrame:
    """Long table of (trade_date, symbol, log_return, features, target).

    Rows lacking any feature (the first 63 days of each stock) are dropped.
    Rows near the end keep a NaN target: they are the ones to forecast today.
    """
    symbol_list = list(symbols)
    adjusted = adjust_for_corporate_actions(
        to_price_rupees(price_table, symbol_list, column="close_paise"),
        corporate_actions,
    )
    raw = {
        column: to_price_rupees(price_table, symbol_list, column=f"{column}_paise")
        for column in ("open", "high", "low", "close")
    }
    market = market_features(index_table)

    frames: list[pd.DataFrame] = []
    for symbol in symbol_list:
        features = stock_features(
            adjusted[symbol],
            raw["open"][symbol],
            raw["high"][symbol],
            raw["low"][symbol],
            raw["close"][symbol],
        )
        features = features.join(market, how="left")
        features.insert(0, "symbol", symbol)
        frames.append(features)

    panel = pd.concat(frames)
    panel.index.name = "trade_date"
    panel = panel.reset_index()
    # A zero price in the raw data makes a log ratio infinite; drop such rows.
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)


def sample_identifiers(portfolio_dir: Path, asset_type: AssetType) -> list[str]:
    """Every stock symbol or fund code of one type in the sample portfolios."""
    identifiers: set[str] = set()
    for path in sorted(portfolio_dir.glob("*.csv")):
        for lot in load_portfolio(path, as_of=date.today()):
            if lot.asset_type is asset_type:
                identifiers.add(lot.identifier)
    return sorted(identifiers)


def sample_stock_symbols(portfolio_dir: Path) -> list[str]:
    """Every NSE stock held directly in the sample portfolios."""
    return sample_identifiers(portfolio_dir, AssetType.EQUITY)
