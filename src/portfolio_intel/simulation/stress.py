"""Stress tests: today's portfolio in past crises and in hypothetical shocks.

Historical replays apply each holding's actual return during a past episode to
today's weights ("what if this portfolio had lived through the COVID crash?").
A holding that was not yet listed gets a stand-in return of beta times the
Nifty 50's move, and the result names those holdings. The episodes come from
the Part 2 drawdown analysis.

Hypothetical shocks need no history: a market fall scaled by each holding's
beta, or a fall in one sector applied to look-through exposures.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import log_returns
from portfolio_intel.analytics.look_through import StockExposure

BETA_LOOKBACK_DAYS = 756


@dataclass(frozen=True)
class StressScenario:
    """A past episode, from the close of ``start`` to the close of ``end``."""

    name: str
    start: date
    end: date


HISTORICAL_SCENARIOS = (
    StressScenario("COVID crash (Feb-Mar 2020)", date(2020, 2, 19), date(2020, 3, 23)),
    StressScenario("Worst day (23 Mar 2020)", date(2020, 3, 20), date(2020, 3, 23)),
    StressScenario("2022 rate-hike sell-off", date(2021, 10, 18), date(2022, 6, 17)),
    StressScenario(
        "Election-results day (4 Jun 2024)", date(2024, 6, 3), date(2024, 6, 4)
    ),
    StressScenario("2024-25 correction", date(2024, 9, 26), date(2025, 3, 4)),
)


@dataclass(frozen=True)
class StressResult:
    """Portfolio return in one scenario, with the Nifty 50's for reference.

    ``proxied_holdings`` lists holdings whose return was estimated from beta
    because they had no prices during the episode.
    """

    scenario: str
    portfolio_return: float
    market_return: float | None
    proxied_holdings: tuple[str, ...]


def holding_betas(
    prices: pd.DataFrame,
    market: pd.Series,
    *,
    lookback_days: int = BETA_LOOKBACK_DAYS,
) -> dict[str, float]:
    """Beta of each holding's daily log returns against the market's, recently.

    Raises:
        ValueError: A holding shares fewer than 60 recent days with the market.
    """
    market_returns = log_returns(market).tail(lookback_days)
    betas: dict[str, float] = {}
    for column in prices.columns:
        paired = pd.concat(
            [log_returns(prices[column]), market_returns], axis=1, join="inner"
        ).dropna()
        if len(paired) < 60:
            raise ValueError(f"Too little recent history to estimate beta for {column}")
        holding, index = paired.iloc[:, 0], paired.iloc[:, 1]
        betas[str(column)] = float(holding.cov(index)) / float(index.var())
    return betas


def price_on(series: pd.Series, day: date) -> float:
    """Last available price on or before ``day``; NaN if none exists."""
    available = series[series.index <= day].dropna()
    return float(available.iloc[-1]) if len(available) else float("nan")


def episode_return(series: pd.Series, scenario: StressScenario) -> float:
    """Simple return over the episode; NaN unless the prices span it.

    A series that starts after the episode began (not yet listed) or stops
    before it ended (delisted, or data that ends earlier) gives NaN, rather
    than reusing a stale price and reporting no move.
    """
    available = series.dropna()
    if available.empty:
        return float("nan")
    if available.index[0] > scenario.start or available.index[-1] < scenario.end:
        return float("nan")
    return price_on(series, scenario.end) / price_on(series, scenario.start) - 1


def historical_stress(
    weights: Mapping[str, float],
    prices: pd.DataFrame,
    market: pd.Series,
    betas: Mapping[str, float],
    scenario: StressScenario,
) -> StressResult | None:
    """Today's weights applied to each holding's actual return in ``scenario``.

    Returns None when the market itself has no prices for the episode, because
    no stand-in return can then be estimated.
    """
    market_move = episode_return(market, scenario)
    if np.isnan(market_move):
        return None
    total = 0.0
    proxied: list[str] = []
    for identifier, weight in weights.items():
        holding_move = episode_return(prices[identifier], scenario)
        # Not listed yet: stand in with its beta times the market's move.
        if np.isnan(holding_move):
            holding_move = betas[identifier] * market_move
            proxied.append(identifier)
        total += weight * holding_move
    return StressResult(
        scenario=scenario.name,
        portfolio_return=total,
        market_return=market_move,
        proxied_holdings=tuple(proxied),
    )


def market_shock(
    weights: Mapping[str, float], betas: Mapping[str, float], *, shock: float
) -> StressResult:
    """Portfolio return if the market moved by ``shock``, scaled by each beta."""
    total = sum(
        weight * betas[identifier] * shock for identifier, weight in weights.items()
    )
    return StressResult(f"Nifty 50 {shock:+.0%}", total, shock, ())


def sector_shock(
    exposures: Sequence[StockExposure],
    sectors: Mapping[str, str],
    *,
    sector: str,
    shock: float,
) -> StressResult:
    """Portfolio return if every stock in ``sector`` moved by ``shock``.

    Uses look-through exposures, so stocks held inside funds are included.
    """
    exposed = sum(e.total_weight for e in exposures if sectors.get(e.symbol) == sector)
    return StressResult(f"{sector} {shock:+.0%}", exposed * shock, None, ())


def run_stress_tests(
    weights: Mapping[str, float],
    prices: pd.DataFrame,
    market: pd.Series,
    *,
    exposures: Sequence[StockExposure],
    sectors: Mapping[str, str],
    largest_sector: str | None,
    scenarios: Sequence[StressScenario] = HISTORICAL_SCENARIOS,
) -> list[StressResult]:
    """Every historical replay the data covers, a 10% market fall and a 20% fall
    in the largest sector."""
    betas = holding_betas(prices[list(weights)], market)
    results: list[StressResult] = []
    for scenario in scenarios:
        result = historical_stress(weights, prices, market, betas, scenario)
        if result is not None:
            results.append(result)
    results.append(market_shock(weights, betas, shock=-0.10))
    if largest_sector is not None:
        results.append(
            sector_shock(exposures, sectors, sector=largest_sector, shock=-0.20)
        )
    return results
