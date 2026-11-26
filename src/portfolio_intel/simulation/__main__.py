"""Command-line entry point: ``python -m portfolio_intel.simulation``.

Backtests the simulated value at risk on every sample portfolio: one forecast
every 21 trading days from 2022, then counts breaches and runs the Kupiec test.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.forecasting.training_data import load_training_prices
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    load_nav_history,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, load_portfolio
from portfolio_intel.simulation.var_backtest import backtest_value_at_risk, kupiec_test

FIRST_TEST_YEAR = 2022


def describe(label: str, backtest: pd.DataFrame) -> str:
    """One table row: breaches and Kupiec p-values at 95% and 99%."""
    months = len(backtest)
    at_95 = kupiec_test(int(backtest["breach_95"].sum()), months, expected_rate=0.05)
    at_99 = kupiec_test(int(backtest["breach_99"].sum()), months, expected_rate=0.01)
    return (
        f"{label:<22} {months:>6} {at_95.breaches:>5} ({at_95.breach_rate:5.1%}) "
        f"p={at_95.p_value:5.3f} {at_99.breaches:>5} ({at_99.breach_rate:5.1%}) "
        f"p={at_99.p_value:5.3f}"
    )


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.simulation")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    parser.add_argument("--first-test-year", type=int, default=FIRST_TEST_YEAR)
    parser.add_argument("--save", type=Path, help="write monthly results to Parquet")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the VaR backtest on every sample portfolio and print the results."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)
    price_table = read_cached_table(paths.equity_prices_path)
    index_table = read_cached_table(paths.index_closes_path)
    corporate_actions = load_reference_corporate_actions(paths)
    stock_prices, fund_prices = load_training_prices(
        paths,
        price_table=price_table,
        corporate_actions=corporate_actions,
        portfolio_dir=arguments.portfolios,
    )
    as_of = max(index_table["trade_date"])

    print(
        f"{'Portfolio':<22} {'months':>6} {'95% VaR breaches':>28} {'99% VaR breaches':>28}"
    )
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
        backtest = backtest_value_at_risk(
            lots,
            market_data.prices,
            training_stock_prices=stock_prices,
            training_fund_prices=fund_prices,
            fund_codes=fund_codes,
            first_test_year=arguments.first_test_year,
        )
        backtest.insert(0, "portfolio", path.stem)
        results.append(backtest)
        print(describe(path.stem, backtest))

    combined = pd.concat(results, ignore_index=True)
    print(describe("All portfolios", combined))
    if arguments.save:
        combined.to_parquet(arguments.save, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
