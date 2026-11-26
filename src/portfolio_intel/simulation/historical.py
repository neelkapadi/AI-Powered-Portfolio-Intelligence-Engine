"""Next-month loss distribution by filtered historical simulation.

Plain historical simulation replays past days, keeping real correlations and
fat tails (Part 2 found excess kurtosis of about 21), but it assumes today's
risk equals the average past risk. Filtered historical simulation fixes that:

1. Divide each holding's past daily return by its volatility at the time
   (EWMA), giving standardized shocks.
2. Draw whole past days at random (every holding's shock from the same day,
   so correlations are kept) and multiply each shock by today's forecast
   daily volatility (HAR, Part 4).
3. Add 21 drawn days to make one month; repeat for thousands of paths.

Results are statistical estimates (float64). A loss in rupees is an estimate
of portfolio value at risk, never a ledger amount (AGENTS.md section 11.1).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from portfolio_intel.analysis.returns import TRADING_DAYS_PER_YEAR, log_returns
from portfolio_intel.forecasting.dataset import HORIZON_DAYS
from portfolio_intel.forecasting.features import ewma_volatility

DEFAULT_PATHS = 10_000
MINIMUM_HISTORY_DAYS = 250
LARGE_LOSS = 0.10
RANDOM_SEED = 11
# One-sided standard normal quantiles for the normal-distribution comparison.
NORMAL_QUANTILES = {0.95: 1.6448536269514722, 0.99: 2.3263478740408408}


class InsufficientSimulationHistoryError(ValueError):
    """The holdings have too few days of common history to simulate from."""


@dataclass(frozen=True)
class TailRisk:
    """Next-month loss estimates as positive fractions of portfolio value.

    Attributes:
        value_at_risk_95: Loss exceeded in 5% of simulated months.
        expected_shortfall_95: Average loss in those worst 5% of months.
        value_at_risk_99: Loss exceeded in 1% of simulated months.
        expected_shortfall_99: Average loss in the worst 1% of months.
        probability_large_loss: Share of months losing more than 10%.
        normal_value_at_risk_99: The 99% VaR a normal distribution with the
            same volatility would give, for comparison.
        normal_expected_shortfall_99: The normal distribution's 99% CVaR.
        history_days: Past days the simulation drew from.
        paths: Number of simulated months.
    """

    value_at_risk_95: float
    expected_shortfall_95: float
    value_at_risk_99: float
    expected_shortfall_99: float
    probability_large_loss: float
    normal_value_at_risk_99: float
    normal_expected_shortfall_99: float
    history_days: int
    paths: int


def standardized_shocks(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns divided by the previous day's EWMA daily volatility.

    Using the previous day's volatility keeps each shock free of its own day's
    return. Only days on which every holding has a shock are kept.
    """
    shocks: dict[str, pd.Series] = {}
    for column in prices.columns:
        returns = log_returns(prices[column])
        daily_volatility = ewma_volatility(returns) / math.sqrt(TRADING_DAYS_PER_YEAR)
        shocks[str(column)] = returns / daily_volatility.shift(1)
    return pd.DataFrame(shocks).replace([np.inf, -np.inf], np.nan).dropna()


def simulate_monthly_returns(
    shocks: NDArray[np.float64],
    daily_volatility: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    paths: int,
    horizon_days: int = HORIZON_DAYS,
    seed: int = RANDOM_SEED,
) -> NDArray[np.float64]:
    """Simulated portfolio simple returns over ``horizon_days`` (one per path).

    ``shocks`` is days x holdings; each path draws whole days with replacement.
    """
    rng = np.random.default_rng(seed)
    drawn_days = rng.integers(0, shocks.shape[0], size=(paths, horizon_days))
    holding_log_returns = (shocks[drawn_days] * daily_volatility).sum(axis=1)
    holding_returns = np.expm1(holding_log_returns)
    return np.asarray(holding_returns @ weights, dtype=np.float64)


def loss_quantiles(
    monthly_returns: NDArray[np.float64], *, confidence: float
) -> tuple[float, float]:
    """VaR and expected shortfall (CVaR) at ``confidence``, as positive losses."""
    cutoff = float(np.quantile(monthly_returns, 1 - confidence))
    tail = monthly_returns[monthly_returns <= cutoff]
    return -cutoff, -float(tail.mean())


def normal_tail_risk(
    monthly_volatility: float, *, confidence: float
) -> tuple[float, float]:
    """VaR and CVaR of a zero-mean normal distribution with this volatility."""
    quantile = NORMAL_QUANTILES[confidence]
    density = math.exp(-(quantile**2) / 2) / math.sqrt(2 * math.pi)
    return quantile * monthly_volatility, monthly_volatility * density / (
        1 - confidence
    )


def simulate_tail_risk(
    prices: pd.DataFrame,
    weights: Mapping[str, float],
    forecast_volatility: Mapping[str, float],
    *,
    paths: int = DEFAULT_PATHS,
    seed: int = RANDOM_SEED,
) -> TailRisk:
    """Filtered historical simulation of next month's portfolio return.

    ``prices`` must hold the history up to the forecast date for every weighted
    holding; ``forecast_volatility`` is annualized (HAR).

    Raises:
        InsufficientSimulationHistoryError: Fewer than 250 common days.
    """
    identifiers = list(weights)
    shocks = standardized_shocks(prices[identifiers])
    if len(shocks) < MINIMUM_HISTORY_DAYS:
        raise InsufficientSimulationHistoryError(
            f"Only {len(shocks)} common days of history; need {MINIMUM_HISTORY_DAYS}"
        )

    root_year = math.sqrt(TRADING_DAYS_PER_YEAR)
    daily_volatility = np.array(
        [forecast_volatility[i] / root_year for i in identifiers]
    )
    weight_vector = np.array([weights[i] for i in identifiers])
    monthly = simulate_monthly_returns(
        shocks.to_numpy(dtype=np.float64),
        daily_volatility,
        weight_vector,
        paths=paths,
        seed=seed,
    )

    value_at_risk_95, shortfall_95 = loss_quantiles(monthly, confidence=0.95)
    value_at_risk_99, shortfall_99 = loss_quantiles(monthly, confidence=0.99)
    normal_var_99, normal_shortfall_99 = normal_tail_risk(
        float(monthly.std()), confidence=0.99
    )
    return TailRisk(
        value_at_risk_95=value_at_risk_95,
        expected_shortfall_95=shortfall_95,
        value_at_risk_99=value_at_risk_99,
        expected_shortfall_99=shortfall_99,
        probability_large_loss=float(np.mean(monthly < -LARGE_LOSS)),
        normal_value_at_risk_99=normal_var_99,
        normal_expected_shortfall_99=normal_shortfall_99,
        history_days=len(shocks),
        paths=paths,
    )
