"""Diversification limits on suggested weights: per holding and per sector.

Sector limits use look-through: a fund counts towards every sector it holds,
so a portfolio of three banking-heavy funds cannot dodge a banking cap.
Foreign shares, bonds, cash and stocks outside the Nifty 500 have no sector
and are not capped.

scipy's optimizers ship without complete type information, so calls into them
carry narrow, named suppressions (AGENTS.md section 11.2).
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from portfolio_intel.analytics.concentration import UNCLASSIFIED_SECTOR, sector_weights
from portfolio_intel.analytics.look_through import (
    OTHER_ASSETS,
    OTHER_ASSETS_NAME,
    look_through_exposures,
)

MAXIMUM_HOLDING_WEIGHT = 0.20
PREFERRED_SECTOR_CAP = 0.30
SECTOR_CAP_STEP = 0.05
UNCAPPED_SECTORS = frozenset({OTHER_ASSETS_NAME, UNCLASSIFIED_SECTOR})
# Solver answers may exceed a limit by rounding error.
LIMIT_TOLERANCE = 1e-6
# Reported breaches ignore excesses under 0.1 percentage point (20.04% is "20%").
REPORTED_BREACH_TOLERANCE = 0.001


@dataclass(frozen=True)
class WeightLimits:
    """Long-only limits every constrained allocation must respect.

    Attributes:
        holding_cap: Largest weight any one holding may have.
        sector_exposures: Fraction of each holding (columns) in each capped
            sector (rows), after looking through funds.
        sector_cap: Largest look-through weight any one sector may have.
    """

    holding_cap: float
    sector_exposures: pd.DataFrame
    sector_cap: float


def sector_exposure_matrix(
    identifiers: Sequence[str],
    *,
    fund_codes: Collection[str],
    fund_holdings: pd.DataFrame,
    isin_symbols: Mapping[str, str],
    industries: Mapping[str, str],
) -> pd.DataFrame:
    """Fraction of each holding in each capped sector (sectors x holdings).

    A stock is 100% in its own industry; a fund is spread over the industries
    of the stocks it discloses.
    """
    sector_labels = {**industries, OTHER_ASSETS: OTHER_ASSETS_NAME}
    columns: dict[str, dict[str, float]] = {}
    for identifier in identifiers:
        exposures = look_through_exposures(
            {identifier: 1.0},
            fund_codes=fund_codes,
            fund_holdings=fund_holdings,
            isin_symbols=isin_symbols,
        )
        by_stock = {exposure.symbol: exposure.total_weight for exposure in exposures}
        columns[identifier] = {
            sector: weight
            for sector, weight in sector_weights(by_stock, sector_labels).items()
            if sector not in UNCAPPED_SECTORS
        }
    matrix = pd.DataFrame(columns, columns=list(identifiers)).fillna(0.0)
    return matrix.sort_index()


def holding_cap_for(count: int) -> float:
    """20% per holding, or an equal share when fewer than five holdings exist."""
    return max(MAXIMUM_HOLDING_WEIGHT, 1 / count)


def is_feasible(
    sector_exposures: pd.DataFrame, *, holding_cap: float, sector_cap: float
) -> bool:
    """Whether some long-only weights summing to 1 meet both caps."""
    count = sector_exposures.shape[1]
    result = linprog(  # pyright: ignore[reportUnknownVariableType]
        c=np.zeros(count),
        A_ub=sector_exposures.to_numpy(dtype=np.float64),
        b_ub=np.full(sector_exposures.shape[0], sector_cap),
        A_eq=np.ones((1, count)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, holding_cap)] * count,
        method="highs",
    )
    return bool(result.status == 0)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def lowest_feasible_sector_cap(
    sector_exposures: pd.DataFrame,
    *,
    holding_cap: float,
    preferred_cap: float = PREFERRED_SECTOR_CAP,
    step: float = SECTOR_CAP_STEP,
) -> float:
    """The preferred sector cap, raised in steps until the holdings can meet it.

    A cap of 100% is always feasible, because no sector can exceed the whole
    portfolio.
    """
    steps = 0
    while True:
        cap = round(preferred_cap + steps * step, 10)
        if cap >= 1.0:
            return 1.0
        if is_feasible(sector_exposures, holding_cap=holding_cap, sector_cap=cap):
            return cap
        steps += 1


def build_weight_limits(sector_exposures: pd.DataFrame) -> WeightLimits:
    """Limits for these holdings, with the sector cap relaxed only if necessary."""
    holding_cap = holding_cap_for(sector_exposures.shape[1])
    return WeightLimits(
        holding_cap=holding_cap,
        sector_exposures=sector_exposures,
        sector_cap=lowest_feasible_sector_cap(
            sector_exposures, holding_cap=holding_cap
        ),
    )


def limit_breaches(weights: Mapping[str, float], limits: WeightLimits) -> list[str]:
    """Holdings and sectors above their limits by more than 0.1 percentage point."""
    breaches = [
        f"{identifier} {weight:.1%} > {limits.holding_cap:.0%}"
        for identifier, weight in weights.items()
        if weight > limits.holding_cap + REPORTED_BREACH_TOLERANCE
    ]
    vector = pd.Series(weights)[limits.sector_exposures.columns]
    sector_totals = limits.sector_exposures.dot(vector)
    for sector, total in sector_totals.items():
        if total > limits.sector_cap + REPORTED_BREACH_TOLERANCE:
            breaches.append(f"{sector} {total:.1%} > {limits.sector_cap:.0%}")
    return breaches
