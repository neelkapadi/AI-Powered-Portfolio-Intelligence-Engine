"""Command-line entry point: ``python -m portfolio_intel.forecasting``.

Builds the forecasting panel for every stock in the sample portfolios, runs
each model walk-forward (one test year at a time), averages HAR with the best
machine-learning model, and prints out-of-sample accuracy plus a
Diebold-Mariano test of the best model against HAR.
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
from portfolio_intel.forecasting.dataset import build_panel, sample_stock_symbols
from portfolio_intel.forecasting.evaluation import (
    combine_predictions,
    score_by_model,
    walk_forward_folds,
    walk_forward_predictions,
)
from portfolio_intel.forecasting.ml_models import gradient_boosting_model, mlp_model
from portfolio_intel.forecasting.significance import compare_models
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    load_reference_corporate_actions,
    read_cached_table,
)

logger = logging.getLogger(__name__)

FIRST_TEST_YEAR = 2022
HAR_NAME = HarModel().name
ML_NAMES = (gradient_boosting_model().name, mlp_model().name)


def all_models(*, include_ml: bool) -> list[VolatilityModel]:
    """Baselines, plus the machine-learning models when requested."""
    models: list[VolatilityModel] = [
        NaiveModel(),
        EwmaModel(),
        HarModel(),
        GarchModel(),
    ]
    if include_ml:
        models.extend([gradient_boosting_model(), mlp_model()])
    return models


def add_combination(predictions: pd.DataFrame) -> pd.DataFrame:
    """Append the average of HAR and whichever ML model scored best."""
    ml_scores = [s for s in score_by_model(predictions) if s.model in ML_NAMES]
    best_ml = ml_scores[0].model
    combined = combine_predictions(
        predictions, [HAR_NAME, best_ml], name=f"HAR + {best_ml} (average)"
    )
    return pd.concat([predictions, combined], ignore_index=True)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.forecasting")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    parser.add_argument("--first-test-year", type=int, default=FIRST_TEST_YEAR)
    parser.add_argument(
        "--baselines-only", action="store_true", help="skip the slower ML models"
    )
    parser.add_argument(
        "--save-predictions", type=Path, help="write out-of-sample forecasts to Parquet"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run the walk-forward comparison and print the scores."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    include_ml = not arguments.baselines_only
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
    logger.info(
        "Panel: %d stocks, %d rows, %d test years",
        panel["symbol"].nunique(),
        len(panel),
        len(folds),
    )

    predictions = walk_forward_predictions(
        panel, all_models(include_ml=include_ml), folds
    )
    if include_ml:
        predictions = add_combination(predictions)
    if arguments.save_predictions:
        predictions.to_parquet(arguments.save_predictions, index=False)

    scores = score_by_model(predictions)
    print(
        f"{'Model':<44} {'QLIKE':>7} {'RMSE':>7} {'MZ a':>7} {'MZ b':>7} {'MZ R2':>7}"
    )
    for score in scores:
        print(
            f"{score.model:<44} {score.qlike:7.4f} {score.rmse:7.4f} "
            f"{score.mz_intercept:7.3f} {score.mz_slope:7.3f} {score.mz_r_squared:7.3f}"
        )

    best = scores[0].model
    if best != HAR_NAME:
        test = compare_models(predictions, best, HAR_NAME)
        print(
            f"\nDiebold-Mariano, {best} vs HAR over {test.days} days: mean QLIKE "
            f"difference {test.mean_difference:+.4f}, statistic {test.statistic:.2f}, "
            f"p-value {test.p_value:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
