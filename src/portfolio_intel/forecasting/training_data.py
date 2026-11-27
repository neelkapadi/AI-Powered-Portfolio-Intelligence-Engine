"""Load the price histories the production HAR models are trained on.

Stocks: split-adjusted closes of every stock in the training portfolios.
Funds: NAVs of every fund in the training portfolios. The set is fixed by the
portfolio files, so NAVs downloaded later (for an uploaded portfolio) never
change what the models learn.
"""

from pathlib import Path

import pandas as pd

from portfolio_intel.forecasting.dataset import (
    sample_identifiers,
    sample_stock_symbols,
)
from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.market_data.nav import to_nav_series
from portfolio_intel.market_data.pipeline import DataPaths, load_nav_history
from portfolio_intel.market_data.price_history import (
    adjust_for_corporate_actions,
    to_close_rupees,
)
from portfolio_intel.portfolio import AssetType


def load_training_prices(
    paths: DataPaths,
    *,
    price_table: pd.DataFrame,
    corporate_actions: list[CorporateAction],
    portfolio_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adjusted stock closes and fund NAVs, one column per stock or fund."""
    symbols = sample_stock_symbols(portfolio_dir)
    stock_prices = adjust_for_corporate_actions(
        to_close_rupees(price_table, symbols), corporate_actions
    )
    fund_prices = pd.DataFrame(
        {
            code: to_nav_series(load_nav_history(paths, code))
            for code in sample_identifiers(portfolio_dir, AssetType.MUTUAL_FUND)
        }
    ).sort_index()
    return stock_prices, fund_prices
