"""How concentrated a set of weights is, by holding and by sector."""

from collections.abc import Mapping

UNCLASSIFIED_SECTOR = "Unclassified"


def herfindahl_index(weights: Mapping[str, float]) -> float:
    """Sum of squared weights: 1/n for n equal holdings, 1 for a single holding.

    Raises:
        ValueError: Weights do not add up to 1 (within rounding).
    """
    total = sum(weights.values())
    if abs(total - 1) > 1e-6:
        raise ValueError(f"Weights must add up to 1, not {total:.6f}")
    return sum(weight**2 for weight in weights.values())


def effective_number_of_holdings(weights: Mapping[str, float]) -> float:
    """How many equal-sized holdings would give the same concentration (1 / HHI)."""
    return 1 / herfindahl_index(weights)


def top_weight(weights: Mapping[str, float], *, count: int) -> float:
    """Combined weight of the ``count`` largest holdings."""
    return sum(sorted(weights.values(), reverse=True)[:count])


def sector_weights(
    weights: Mapping[str, float], sectors: Mapping[str, str]
) -> dict[str, float]:
    """Total weight per sector, largest first.

    Identifiers without a known sector are grouped as ``Unclassified`` rather
    than dropped, so the weights still add up.
    """
    totals: dict[str, float] = {}
    for identifier, weight in weights.items():
        sector = sectors.get(identifier, UNCLASSIFIED_SECTOR)
        totals[sector] = totals.get(sector, 0.0) + weight
    return dict(sorted(totals.items(), key=lambda item: item[1], reverse=True))
