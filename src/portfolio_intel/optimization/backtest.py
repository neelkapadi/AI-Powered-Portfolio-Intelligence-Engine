"""Walk-forward check: would the suggested weights have lowered risk?

Every 21 trading days from the first test year, each method reweights the
holdings already bought, using only data available that day (HAR refitted
on data ending 21 trading days before each test year, as in Part 4c). The
next 21 days' realized volatility and return of those fixed weights are then
compared with keeping the current weights.

Limitation: sector exposures use the latest fund disclosures for every date,
because past monthly disclosures were not collected.
"""

from collections.abc import Collection, Sequence
from datetime import date

import numpy as np
import pandas as pd

from portfolio_intel.forecasting.dataset import HORIZON_DAYS
from portfolio_intel.forecasting.evaluation import walk_forward_folds
from portfolio_intel.forecasting.portfolio_forecast import (
    fit_holding_models,
    fixed_weight_volatility,
    forecast_holding_volatility,
    weights_on_day,
)
from portfolio_intel.optimization.covariance import (
    forecast_covariance,
    shrunk_correlation,
)
from portfolio_intel.optimization.limits import build_weight_limits
from portfolio_intel.optimization.suggestions import (
    CURRENT_WEIGHTS,
    allocate_all,
    turnover,
)
from portfolio_intel.portfolio import Lot


def fixed_weight_return(
    prices: pd.DataFrame, weights: dict[str, float], *, start: date, end: date
) -> float:
    """Simple return of weights bought at ``start``'s close and held to ``end``."""
    growth = prices.loc[end, list(weights)] / prices.loc[start, list(weights)]
    return float(np.dot(growth.to_numpy(dtype=np.float64), list(weights.values())) - 1)


def backtest_allocations(
    lots: Sequence[Lot],
    prices: pd.DataFrame,
    *,
    training_stock_prices: pd.DataFrame,
    training_fund_prices: pd.DataFrame,
    fund_codes: Collection[str],
    sector_exposures: pd.DataFrame,
    first_test_year: int,
    step_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Realized next-month risk and return of each method's weights over time.

    Returns:
        One row per forecast date and method (current weights included):
        as_of, method, forecast and realized volatility, realized return,
        turnover and the sector cap used.
    """
    calendar = list(prices.index)
    rows: list[dict[str, object]] = []
    for fold in walk_forward_folds(calendar, first_test_year=first_test_year):
        models = fit_holding_models(
            training_stock_prices, training_fund_prices, train_end=fold.train_end
        )
        start = calendar.index(fold.test_start)
        end = calendar.index(fold.test_end)
        for position in range(start, end + 1, step_days):
            # Each check needs a complete 21-day window after it.
            if position + HORIZON_DAYS >= len(calendar):
                break
            as_of = calendar[position]
            horizon_end = calendar[position + HORIZON_DAYS]
            current = weights_on_day(lots, prices, position=position)
            if current is None:
                continue

            held = prices[list(current)]
            volatility = forecast_holding_volatility(
                models, held, fund_codes=fund_codes, as_of=as_of
            )
            covariance = forecast_covariance(
                volatility, shrunk_correlation(held, as_of=as_of)
            )
            limits = build_weight_limits(sector_exposures[list(current)])
            candidates: dict[str, dict[str, float]] = {CURRENT_WEIGHTS: current}
            for method, weights in allocate_all(covariance, limits).items():
                candidates[method.value] = weights

            matrix = covariance.loc[list(current), list(current)].to_numpy()
            for name, weights in candidates.items():
                vector = np.array(list(weights.values()), dtype=np.float64)
                rows.append(
                    {
                        "as_of": as_of,
                        "method": name,
                        "forecast_volatility": float(np.sqrt(vector @ matrix @ vector)),
                        "realized_volatility": fixed_weight_volatility(
                            prices, weights, start=as_of, end=horizon_end
                        ),
                        "realized_return": fixed_weight_return(
                            prices, weights, start=as_of, end=horizon_end
                        ),
                        "turnover": turnover(current, weights),
                        "sector_cap": limits.sector_cap,
                    }
                )
    return pd.DataFrame(rows)


def summarize_backtest(backtest: pd.DataFrame) -> pd.DataFrame:
    """Per method: average realized risk and return, and how often it beat current.

    Volatility reduction compares each month with the current weights' same
    month, so calm and turbulent periods are matched.
    """
    # Results for several portfolios are matched by portfolio and date.
    months = ["portfolio", "as_of"] if "portfolio" in backtest else ["as_of"]
    pivot = backtest.pivot_table(
        index=months,
        columns="method",
        values="realized_volatility",
    )
    current = pivot[CURRENT_WEIGHTS]
    rows: list[dict[str, object]] = []
    for method, group in backtest.groupby("method", sort=False):
        method_volatility = pivot[method]
        rows.append(
            {
                "method": method,
                "months": len(group),
                "realized_volatility": float(group["realized_volatility"].mean()),
                "volatility_change": float((method_volatility / current - 1).mean()),
                "months_less_volatile": float((method_volatility < current).mean()),
                "monthly_return": float(group["realized_return"].mean()),
                "worst_month": float(group["realized_return"].min()),
                "turnover": float(group["turnover"].mean()),
            }
        )
    return pd.DataFrame(rows).set_index("method")
