"""Command-line entry point: ``python -m portfolio_intel.optimization``.

Walk-forward check of every allocation method on every sample portfolio: one
reallocation every 21 trading days from 2022, compared with keeping the
current weights over the following 21 days.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.forecasting.training_data import load_training_prices
from portfolio_intel.market_data.fund_holdings import isin_to_symbol, load_fund_holdings
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    latest_fund_holdings_path,
    load_nav_history,
    load_nifty_500_list,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.optimization.backtest import (
    backtest_allocations,
    summarize_backtest,
)
from portfolio_intel.optimization.limits import sector_exposure_matrix
from portfolio_intel.portfolio import AssetType, load_portfolio

FIRST_TEST_YEAR = 2022


def format_summary(label: str, summary: pd.DataFrame) -> str:
    """One block of the results table: each method's realized risk and return."""
    lines = [
        f"{label}",
        f"  {'Method':<26} {'months':>6} {'realized vol':>12} {'vs current':>10} "
        f"{'calmer months':>13} {'avg month':>9} {'worst month':>11} {'turnover':>8}",
    ]
    for method, row in summary.iterrows():
        lines.append(
            f"  {method!s:<26} {row['months']:>6.0f} {row['realized_volatility']:>12.1%} "
            f"{row['volatility_change']:>+10.1%} {row['months_less_volatile']:>13.0%} "
            f"{row['monthly_return']:>+9.2%} {row['worst_month']:>+11.1%} "
            f"{row['turnover']:>8.0%}"
        )
    return "\n".join(lines)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.optimization")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    parser.add_argument("--first-test-year", type=int, default=FIRST_TEST_YEAR)
    parser.add_argument("--save", type=Path, help="write monthly results to Parquet")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the allocation backtest on every sample portfolio and print the results."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)
    price_table = read_cached_table(paths.equity_prices_path)
    index_table = read_cached_table(paths.index_closes_path)
    corporate_actions = load_reference_corporate_actions(paths)
    fund_holdings = load_fund_holdings(latest_fund_holdings_path(paths))
    isin_symbols = isin_to_symbol(price_table)
    nifty_500 = load_nifty_500_list(paths)
    industries = dict(zip(nifty_500["symbol"], nifty_500["industry"], strict=True))
    stock_prices, fund_prices = load_training_prices(
        paths,
        price_table=price_table,
        corporate_actions=corporate_actions,
        portfolio_dir=arguments.portfolios,
    )
    as_of = max(index_table["trade_date"])

    results: list[pd.DataFrame] = []
    for path in sorted(arguments.portfolios.glob("*.csv")):
        lots = load_portfolio(path, as_of=as_of)
        fund_codes = {
            lot.identifier for lot in lots if lot.asset_type is AssetType.MUTUAL_FUND
        }
        market_data = build_market_data(
            lots,
            price_table=price_table,
            index_table=index_table,
            corporate_actions=corporate_actions,
            nav_histories={code: load_nav_history(paths, code) for code in fund_codes},
            as_of=as_of,
        )
        sector_exposures = sector_exposure_matrix(
            sorted({lot.identifier for lot in lots}),
            fund_codes=fund_codes,
            fund_holdings=fund_holdings,
            isin_symbols=isin_symbols,
            industries=industries,
        )
        backtest = backtest_allocations(
            lots,
            market_data.prices,
            training_stock_prices=stock_prices,
            training_fund_prices=fund_prices,
            fund_codes=fund_codes,
            sector_exposures=sector_exposures,
            first_test_year=arguments.first_test_year,
        )
        backtest.insert(0, "portfolio", path.stem)
        results.append(backtest)
        print(format_summary(path.stem, summarize_backtest(backtest)))
        print()

    combined = pd.concat(results, ignore_index=True)
    print(format_summary("All portfolios", summarize_backtest(combined)))
    if arguments.save:
        combined.to_parquet(arguments.save, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
