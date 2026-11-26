from datetime import date
from decimal import Decimal

import pytest

from portfolio_intel.analytics.valuation import (
    MissingPriceError,
    PricePoint,
    holding_weights,
    round_to_paise,
    total_cost_basis_inr,
    total_market_value_inr,
    value_holdings,
)
from portfolio_intel.portfolio import AssetType, Lot

TODAY = date(2026, 11, 25)


def make_lot(identifier: str, quantity: str, price: str) -> Lot:
    asset_type = AssetType.MUTUAL_FUND if identifier.isdigit() else AssetType.EQUITY
    return Lot(
        asset_type, identifier, Decimal(quantity), Decimal(price), date(2024, 1, 1)
    )


def test_lots_of_one_stock_are_combined_and_valued_exactly() -> None:
    lots = [make_lot("TCS", "10", "3000"), make_lot("TCS", "5", "3600")]
    prices = {"TCS": PricePoint(TODAY, Decimal("3500.55"))}

    holdings = value_holdings(lots, prices)

    assert len(holdings) == 1
    tcs = holdings[0]
    assert tcs.quantity == Decimal("15")
    assert tcs.cost_basis_inr == Decimal("48000.00")
    assert tcs.market_value_inr == Decimal("52508.25")
    assert tcs.unrealized_gain_inr == Decimal("4508.25")


def test_fund_value_is_rounded_to_the_paise() -> None:
    lots = [make_lot("120716", "12.345", "150")]
    prices = {"120716": PricePoint(TODAY, Decimal("181.9059"))}

    holdings = value_holdings(lots, prices)

    # 12.345 x 181.9059 = 2245.6283355, which rounds to 2245.63.
    assert holdings[0].market_value_inr == Decimal("2245.63")


def test_holdings_are_sorted_largest_first_and_totalled() -> None:
    lots = [make_lot("ITC", "10", "300"), make_lot("TCS", "10", "3000")]
    prices = {
        "ITC": PricePoint(TODAY, Decimal("310")),
        "TCS": PricePoint(TODAY, Decimal("2900")),
    }

    holdings = value_holdings(lots, prices)

    assert [holding.identifier for holding in holdings] == ["TCS", "ITC"]
    assert total_market_value_inr(holdings) == Decimal("32100.00")
    assert total_cost_basis_inr(holdings) == Decimal("33000.00")


def test_weights_are_shares_of_market_value() -> None:
    lots = [make_lot("ITC", "10", "300"), make_lot("TCS", "10", "3000")]
    prices = {
        "ITC": PricePoint(TODAY, Decimal("250")),
        "TCS": PricePoint(TODAY, Decimal("750")),
    }

    weights = holding_weights(value_holdings(lots, prices))

    assert weights == pytest.approx({"TCS": 0.75, "ITC": 0.25})


def test_missing_price_raises() -> None:
    lots = [make_lot("TCS", "10", "3000"), make_lot("ITC", "10", "300")]

    with pytest.raises(MissingPriceError, match="ITC"):
        value_holdings(lots, {"TCS": PricePoint(TODAY, Decimal("3500"))})


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("2245.625", "2245.63"), ("2245.624", "2245.62"), ("-1.005", "-1.01")],
)
def test_rounding_takes_halves_away_from_zero(amount: str, expected: str) -> None:
    rounded = round_to_paise(Decimal(amount))

    assert rounded == Decimal(expected)
