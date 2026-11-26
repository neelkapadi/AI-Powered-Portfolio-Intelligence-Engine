"""Load the price histories the production HAR models are trained on.

Stocks: split-adjusted closes of every stock in the sample portfolios.
Funds: NAVs of every scheme whose history has been downloaded.
"""

from pathlib import Path

import pandas as pd

from portfolio_intel.forecasting.dataset import sample_stock_symbols
from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.market_data.nav import to_nav_series
from portfolio_intel.market_data.pipeline import DataPaths, load_nav_history
from portfolio_intel.market_data.price_history import (
    adjust_for_corporate_actions,
    to_close_rupees,
)


def downloaded_scheme_codes(paths: DataPaths) -> list[str]:
    """AMFI codes of every fund whose NAV history is in ``raw/nav``."""
    return sorted(path.stem for path in (paths.raw_dir / "nav").glob("*.json"))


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
            for code in downloaded_scheme_codes(paths)
        }
    ).sort_index()
    return stock_prices, fund_prices
