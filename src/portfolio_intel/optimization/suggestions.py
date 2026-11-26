"""Reallocation suggestions for the current holdings, compared with today's weights.

Each method's weights are summarized with the same measures as the current
portfolio, so the trade-off is visible: how much forecast risk falls, how
concentrated the result is, and how much would have to be traded.

Weights and rupee amounts here are statistical estimates (float64), not
orders: no quantities are computed and no new securities are suggested
(AGENTS.md section 11.1).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portfolio_intel.analytics.concentration import effective_number_of_holdings
from portfolio_intel.optimization.allocation import AllocationMethod, allocate
from portfolio_intel.optimization.covariance import (
    forecast_covariance,
    shrunk_correlation,
)
from portfolio_intel.optimization.limits import (
    PREFERRED_SECTOR_CAP,
    WeightLimits,
    build_weight_limits,
    limit_breaches,
)
from portfolio_intel.simulation.historical import (
    InsufficientSimulationHistoryError,
    simulate_tail_risk,
)

CURRENT_WEIGHTS = "Current weights"


@dataclass(frozen=True)
class AllocationSummary:
    """One set of weights and what it would mean for risk and concentration.

    Attributes:
        method: ``Current weights`` or an allocation method's name.
        weights: Weight per holding, summing to 1.
        forecast_volatility: Annualized volatility from the covariance forecast.
        value_at_risk_95: Simulated next-month 95% VaR, or None with under a
            year of common history.
        largest_sector: Largest capped sector after look-through, if any.
        largest_sector_weight: Its look-through weight.
        effective_holdings: How many equal holdings give the same concentration.
        largest_bet_weight: Weight of the largest group of holdings that move
            together.
        risk_contributions: Each holding's share of forecast variance.
        turnover: Share of the portfolio that would be sold (and bought) to
            move from the current weights.
        limit_breaches: Holdings and sectors above their limits.
    """

    method: str
    weights: dict[str, float]
    forecast_volatility: float
    value_at_risk_95: float | None
    largest_sector: str | None
    largest_sector_weight: float
    effective_holdings: float
    largest_bet_weight: float
    risk_contributions: dict[str, float]
    turnover: float
    limit_breaches: tuple[str, ...]


@dataclass(frozen=True)
class ReallocationSuggestions:
    """Current weights first, then one summary per allocation method.

    ``sector_cap`` is above ``preferred_sector_cap`` when the current holdings
    cannot be spread thinly enough across sectors.
    """

    as_of: date
    holding_cap: float
    sector_cap: float
    preferred_sector_cap: float
    allocations: list[AllocationSummary]


def turnover(current: Mapping[str, float], target: Mapping[str, float]) -> float:
    """Half the sum of absolute weight changes: the share traded each way."""
    return sum(abs(target[i] - current[i]) for i in current) / 2


def allocate_all(
    covariance: pd.DataFrame, limits: WeightLimits
) -> dict[AllocationMethod, dict[str, float]]:
    """Weights from every allocation method for the same holdings."""
    return {
        method: {
            str(i): float(w) for i, w in allocate(method, covariance, limits).items()
        }
        for method in AllocationMethod
    }


def summarize_allocation(
    method: str,
    weights: Mapping[str, float],
    *,
    current_weights: Mapping[str, float],
    covariance: pd.DataFrame,
    limits: WeightLimits,
    bets: Sequence[Sequence[str]],
    prices: pd.DataFrame,
    holding_volatility: Mapping[str, float],
) -> AllocationSummary:
    """Risk, concentration and turnover measures for one set of weights."""
    identifiers = list(covariance.index)
    vector = np.array([weights[i] for i in identifiers], dtype=np.float64)
    matrix = covariance.to_numpy(dtype=np.float64)
    contributions = vector * (matrix @ vector)
    variance = float(contributions.sum())

    exposures = limits.sector_exposures[identifiers]
    sector_totals = exposures.to_numpy(dtype=np.float64) @ vector
    if sector_totals.size == 0:
        largest_sector, largest_sector_weight = None, 0.0
    else:
        largest = int(np.argmax(sector_totals))
        largest_sector = str(exposures.index[largest])
        largest_sector_weight = float(sector_totals[largest])

    try:
        value_at_risk: float | None = simulate_tail_risk(
            prices[identifiers], weights, holding_volatility
        ).value_at_risk_95
    except InsufficientSimulationHistoryError:
        value_at_risk = None

    return AllocationSummary(
        method=method,
        weights=dict(weights),
        forecast_volatility=float(np.sqrt(variance)),
        value_at_risk_95=value_at_risk,
        largest_sector=largest_sector,
        largest_sector_weight=largest_sector_weight,
        effective_holdings=effective_number_of_holdings(weights),
        largest_bet_weight=max(sum(weights[i] for i in group) for group in bets),
        risk_contributions={
            i: float(c) / variance
            for i, c in zip(identifiers, contributions, strict=True)
        },
        turnover=turnover(current_weights, weights),
        limit_breaches=tuple(limit_breaches(weights, limits)),
    )


def suggest_allocations(
    current_weights: Mapping[str, float],
    prices: pd.DataFrame,
    *,
    holding_volatility: Mapping[str, float],
    sector_exposures: pd.DataFrame,
    bets: Sequence[Sequence[str]],
    as_of: date,
) -> ReallocationSuggestions:
    """Compare today's weights with every risk-based reallocation of the same holdings.

    ``holding_volatility`` is each holding's HAR forecast; ``sector_exposures``
    comes from ``sector_exposure_matrix``; ``bets`` are groups of holdings that
    move together (``correlation_clusters``).
    """
    identifiers = list(current_weights)
    held_prices = prices[identifiers]
    correlation = shrunk_correlation(held_prices, as_of=as_of)
    covariance = forecast_covariance(
        {i: holding_volatility[i] for i in identifiers}, correlation
    )
    limits = build_weight_limits(sector_exposures[identifiers])

    candidates: dict[str, Mapping[str, float]] = {CURRENT_WEIGHTS: current_weights}
    for method, weights in allocate_all(covariance, limits).items():
        candidates[method.value] = weights

    summaries = [
        summarize_allocation(
            name,
            weights,
            current_weights=current_weights,
            covariance=covariance,
            limits=limits,
            bets=bets,
            prices=held_prices,
            holding_volatility=holding_volatility,
        )
        for name, weights in candidates.items()
    ]
    return ReallocationSuggestions(
        as_of=as_of,
        holding_cap=limits.holding_cap,
        sector_cap=limits.sector_cap,
        preferred_sector_cap=PREFERRED_SECTOR_CAP,
        allocations=summaries,
    )
