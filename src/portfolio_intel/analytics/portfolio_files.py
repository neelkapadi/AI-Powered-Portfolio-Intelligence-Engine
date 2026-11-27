"""Analyse portfolio CSV files against the locally built market data.

Loading the shared inputs (price tables, fund holdings, industries and the
fitted volatility models) takes most of the time, so it happens once and is
reused for every portfolio file.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from portfolio_intel.analytics.portfolio_analysis import (
    PortfolioMarketData,
    build_market_data,
)
from portfolio_intel.analytics.report import PortfolioAnalytics, analyze_portfolio
from portfolio_intel.analytics.risk import DEFAULT_RISK_FREE_RATE
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    fit_holding_models,
)
from portfolio_intel.forecasting.training_data import load_training_prices
from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.market_data.fund_holdings import isin_to_symbol, load_fund_holdings
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    latest_fund_holdings_path,
    load_nav_history,
    load_nifty_500_list,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, Lot, load_portfolio


@dataclass(frozen=True)
class AnalysisInputs:
    """Everything shared by the analyses of different portfolios."""

    paths: DataPaths
    price_table: pd.DataFrame
    index_table: pd.DataFrame
    corporate_actions: list[CorporateAction]
    fund_holdings: pd.DataFrame
    isin_symbols: dict[str, str]
    industries: dict[str, str]
    volatility_models: HoldingVolatilityModels


def load_analysis_inputs(
    data_dir: Path, *, training_portfolios: Path
) -> AnalysisInputs:
    """Load the cached market data and fit the volatility models once.

    ``training_portfolios`` is the folder whose stocks train the HAR models.
    """
    paths = DataPaths(data_dir)
    price_table = read_cached_table(paths.equity_prices_path)
    corporate_actions = load_reference_corporate_actions(paths)
    nifty_500 = load_nifty_500_list(paths)
    stock_prices, fund_prices = load_training_prices(
        paths,
        price_table=price_table,
        corporate_actions=corporate_actions,
        portfolio_dir=training_portfolios,
    )
    return AnalysisInputs(
        paths=paths,
        price_table=price_table,
        index_table=read_cached_table(paths.index_closes_path),
        corporate_actions=corporate_actions,
        fund_holdings=load_fund_holdings(latest_fund_holdings_path(paths)),
        isin_symbols=isin_to_symbol(price_table),
        industries=dict(zip(nifty_500["symbol"], nifty_500["industry"], strict=True)),
        volatility_models=fit_holding_models(stock_prices, fund_prices),
    )


def load_portfolio_market_data(
    portfolio_path: Path, inputs: AnalysisInputs, *, as_of: date
) -> tuple[list[Lot], PortfolioMarketData]:
    """The lots in one portfolio CSV file and the market data they need."""
    lots = load_portfolio(portfolio_path, as_of=as_of)
    nav_histories = {
        lot.identifier: load_nav_history(inputs.paths, lot.identifier)
        for lot in lots
        if lot.asset_type is AssetType.MUTUAL_FUND
    }
    market_data = build_market_data(
        lots,
        price_table=inputs.price_table,
        index_table=inputs.index_table,
        corporate_actions=inputs.corporate_actions,
        nav_histories=nav_histories,
        as_of=as_of,
    )
    return lots, market_data


def analyze_portfolio_file(
    portfolio_path: Path,
    inputs: AnalysisInputs,
    *,
    as_of: date,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> PortfolioAnalytics:
    """The full analytics report for one portfolio CSV file."""
    lots, market_data = load_portfolio_market_data(portfolio_path, inputs, as_of=as_of)
    return analyze_portfolio(
        lots,
        market_data,
        fund_holdings=inputs.fund_holdings,
        isin_symbols=inputs.isin_symbols,
        industries=inputs.industries,
        as_of=as_of,
        risk_free_rate=risk_free_rate,
        volatility_models=inputs.volatility_models,
    )
