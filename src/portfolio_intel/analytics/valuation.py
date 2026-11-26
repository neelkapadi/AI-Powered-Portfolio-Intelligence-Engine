"""What each holding is worth today, in exact rupees.

Money values are Decimal rounded to the paise (AGENTS.md section 11.1). Weights
are statistics, so ``holding_weights`` is the one place they become float64.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from portfolio_intel.portfolio import AssetType, Lot

ONE_PAISA = Decimal("0.01")


@dataclass(frozen=True)
class PricePoint:
    """A closing price or NAV in rupees and the trading day it belongs to."""

    trade_date: date
    price_inr: Decimal


@dataclass(frozen=True)
class HoldingValue:
    """One stock or fund with all its lots combined."""

    asset_type: AssetType
    identifier: str
    quantity: Decimal
    cost_basis_inr: Decimal
    price: PricePoint
    market_value_inr: Decimal

    @property
    def unrealized_gain_inr(self) -> Decimal:
        return self.market_value_inr - self.cost_basis_inr


class MissingPriceError(LookupError):
    """A holding has no price on or before the valuation date."""


def round_to_paise(amount: Decimal) -> Decimal:
    """Round a rupee amount to the paise, halves away from zero."""
    return amount.quantize(ONE_PAISA, rounding=ROUND_HALF_UP)


def value_holdings(
    lots: Sequence[Lot], prices: Mapping[str, PricePoint]
) -> list[HoldingValue]:
    """Combine lots per identifier and value them at the given prices.

    ``prices`` maps each NSE symbol or AMFI scheme code to its latest price.
    Holdings are returned largest market value first.

    Raises:
        MissingPriceError: A held identifier has no price.
    """
    missing = sorted({lot.identifier for lot in lots} - set(prices))
    if missing:
        raise MissingPriceError(f"No price for: {missing}")

    quantities: dict[str, Decimal] = {}
    costs: dict[str, Decimal] = {}
    asset_types: dict[str, AssetType] = {}
    for lot in lots:
        quantities[lot.identifier] = (
            quantities.get(lot.identifier, Decimal(0)) + lot.quantity
        )
        lot_cost = lot.quantity * lot.purchase_price_inr
        costs[lot.identifier] = costs.get(lot.identifier, Decimal(0)) + lot_cost
        asset_types[lot.identifier] = lot.asset_type

    holdings = [
        HoldingValue(
            asset_type=asset_types[identifier],
            identifier=identifier,
            quantity=quantity,
            cost_basis_inr=round_to_paise(costs[identifier]),
            price=prices[identifier],
            market_value_inr=round_to_paise(quantity * prices[identifier].price_inr),
        )
        for identifier, quantity in quantities.items()
    ]
    holdings.sort(key=lambda holding: holding.market_value_inr, reverse=True)
    return holdings


def total_market_value_inr(holdings: Sequence[HoldingValue]) -> Decimal:
    """Sum of market values in exact rupees."""
    return sum((holding.market_value_inr for holding in holdings), start=Decimal(0))


def total_cost_basis_inr(holdings: Sequence[HoldingValue]) -> Decimal:
    """Sum of amounts invested in exact rupees."""
    return sum((holding.cost_basis_inr for holding in holdings), start=Decimal(0))


def holding_weights(holdings: Sequence[HoldingValue]) -> dict[str, float]:
    """Share of total market value per identifier, as float64 statistics.

    This is the single boundary where money values become portfolio weights.

    Raises:
        ValueError: The portfolio has no value, so weights are undefined.
    """
    total = total_market_value_inr(holdings)
    if total <= 0:
        raise ValueError("Weights are undefined for a portfolio with no value")
    return {
        holding.identifier: float(holding.market_value_inr / total)
        for holding in holdings
    }
