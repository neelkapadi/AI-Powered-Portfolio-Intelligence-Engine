"""Check value at risk against what actually happened (Kupiec test).

A 95% VaR should be breached in about 5% of months. Every 21 trading days the
simulation forecasts next month's VaR using only data available then, and the
realized return of the same holdings decides whether it was breached. The
Kupiec proportion-of-failures test asks whether the breach rate is consistent
with the intended 5% (or 1%). Steps of 21 days make the months
non-overlapping, so breaches are independent enough for the test.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_intel.forecasting.dataset import HORIZON_DAYS
from portfolio_intel.forecasting.evaluation import walk_forward_folds
from portfolio_intel.forecasting.portfolio_forecast import (
    fit_holding_models,
    forecast_holding_volatility,
    weights_on_day,
)
from portfolio_intel.portfolio import Lot
from portfolio_intel.simulation.historical import simulate_tail_risk

BACKTEST_PATHS = 5_000


@dataclass(frozen=True)
class KupiecResult:
    """Breach count against the expected rate, with the test's p-value."""

    observations: int
    breaches: int
    expected_rate: float
    statistic: float
    p_value: float

    @property
    def breach_rate(self) -> float:
        return self.breaches / self.observations


def log_likelihood(breaches: int, observations: int, rate: float) -> float:
    """Binomial log-likelihood of ``breaches`` in ``observations`` at ``rate``."""
    misses = observations - breaches
    total = 0.0
    if breaches:
        total += breaches * math.log(rate)
    if misses:
        total += misses * math.log(1 - rate)
    return total


def kupiec_test(
    breaches: int, observations: int, *, expected_rate: float
) -> KupiecResult:
    """Likelihood-ratio test that the true breach rate equals ``expected_rate``.

    The statistic is chi-squared with one degree of freedom under the null.

    Raises:
        ValueError: No observations, or more breaches than observations.
    """
    if observations <= 0 or not 0 <= breaches <= observations:
        raise ValueError("Breaches must be between 0 and a positive observation count")
    observed_rate = breaches / observations
    statistic = 2 * (
        log_likelihood(breaches, observations, observed_rate)
        - log_likelihood(breaches, observations, expected_rate)
    )
    p_value = math.erfc(math.sqrt(max(statistic, 0.0) / 2))
    return KupiecResult(observations, breaches, expected_rate, statistic, p_value)


def backtest_value_at_risk(
    lots: Sequence[Lot],
    prices: pd.DataFrame,
    *,
    training_stock_prices: pd.DataFrame,
    training_fund_prices: pd.DataFrame,
    fund_codes: Collection[str],
    first_test_year: int,
    paths: int = BACKTEST_PATHS,
) -> pd.DataFrame:
    """Monthly VaR forecasts and the realized return that followed each one.

    Returns:
        One row per month: as_of, var_95, var_99, realized_return, and whether
        each VaR was breached.
    """
    calendar = list(prices.index)
    rows: list[dict[str, object]] = []
    for fold in walk_forward_folds(calendar, first_test_year=first_test_year):
        models = fit_holding_models(
            training_stock_prices, training_fund_prices, train_end=fold.train_end
        )
        start, end = calendar.index(fold.test_start), calendar.index(fold.test_end)
        for position in range(start, end + 1, HORIZON_DAYS):
            if position + HORIZON_DAYS >= len(calendar):
                break
            weights = weights_on_day(lots, prices, position=position)
            if weights is None:
                continue
            as_of = calendar[position]
            history: pd.DataFrame = prices.iloc[: position + 1][list(weights)]
            forecasts = forecast_holding_volatility(
                models, history, fund_codes=fund_codes, as_of=as_of
            )
            tail = simulate_tail_risk(history, weights, forecasts, paths=paths)

            # Realized simple return of the same weights over the next 21 days.
            today = prices.iloc[position][list(weights)].to_numpy(dtype=np.float64)
            later = prices.iloc[position + HORIZON_DAYS][list(weights)].to_numpy(
                dtype=np.float64
            )
            realized = float(
                np.dot(np.array(list(weights.values())), later / today - 1)
            )
            rows.append(
                {
                    "as_of": as_of,
                    "var_95": tail.value_at_risk_95,
                    "var_99": tail.value_at_risk_99,
                    "realized_return": realized,
                    "breach_95": realized < -tail.value_at_risk_95,
                    "breach_99": realized < -tail.value_at_risk_99,
                }
            )
    return pd.DataFrame(rows)
