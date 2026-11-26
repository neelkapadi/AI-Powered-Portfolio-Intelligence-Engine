"""Command-line entry point: ``python -m portfolio_intel.forecasting``.

Builds the forecasting panel for every stock in the sample portfolios, runs
each model walk-forward (one test year at a time) and prints how accurate the
out-of-sample forecasts were.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from portfolio_intel.forecasting.baselines import (
    EwmaModel,
    GarchModel,
    HarModel,
    NaiveModel,
    VolatilityModel,
)
from portfolio_intel.forecasting.dataset import build_panel
from portfolio_intel.forecasting.evaluation import (
    score_by_model,
    walk_forward_folds,
    walk_forward_predictions,
)
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, load_portfolio

FIRST_TEST_YEAR = 2022


def sample_stock_symbols(portfolio_dir: Path) -> list[str]:
    """Every NSE stock held directly in the sample portfolios."""
    symbols: set[str] = set()
    for path in sorted(portfolio_dir.glob("*.csv")):
        for lot in load_portfolio(path, as_of=pd.Timestamp.today().date()):
            if lot.asset_type is AssetType.EQUITY:
                symbols.add(lot.identifier)
    return sorted(symbols)


def baseline_models() -> list[VolatilityModel]:
    """The models every machine-learning forecast must beat."""
    return [NaiveModel(), EwmaModel(), HarModel(), GarchModel()]


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.forecasting")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    parser.add_argument("--first-test-year", type=int, default=FIRST_TEST_YEAR)
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the walk-forward comparison and print the scores."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)
    panel = build_panel(
        read_cached_table(paths.equity_prices_path),
        read_cached_table(paths.index_closes_path),
        symbols=sample_stock_symbols(arguments.portfolios),
        corporate_actions=load_reference_corporate_actions(paths),
    )
    folds = walk_forward_folds(
        sorted(set(panel["trade_date"])), first_test_year=arguments.first_test_year
    )
    predictions = walk_forward_predictions(panel, baseline_models(), folds)

    print(
        f"{panel['symbol'].nunique()} stocks, {len(panel):,} rows, {len(folds)} test years"
    )
    print(
        f"{'Model':<26} {'QLIKE':>7} {'RMSE':>7} {'MZ a':>7} {'MZ b':>7} {'MZ R2':>7}"
    )
    for score in score_by_model(predictions):
        print(
            f"{score.model:<26} {score.qlike:7.4f} {score.rmse:7.4f} "
            f"{score.mz_intercept:7.3f} {score.mz_slope:7.3f} {score.mz_r_squared:7.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
