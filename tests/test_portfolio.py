from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from portfolio_intel.portfolio import (
    AssetType,
    Lot,
    PortfolioValidationError,
    load_portfolio,
)

AS_OF = date(2026, 11, 25)
HEADER = "asset_type,identifier,quantity,purchase_price_inr,purchase_date\n"


def write_portfolio(tmp_path: Path, body: str) -> Path:
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio_path.write_text(HEADER + body, encoding="utf-8")
    return portfolio_path


def test_valid_portfolio_loads_exact_lots(tmp_path: Path) -> None:
    portfolio_path = write_portfolio(
        tmp_path,
        "EQUITY,reliance,10,1334.35,2024-10-28\nmutual_fund,120716,12.345,150.5,2023-01-02\n",
    )

    lots = load_portfolio(portfolio_path, as_of=AS_OF)

    assert lots == [
        Lot(
            AssetType.EQUITY,
            "RELIANCE",
            Decimal("10"),
            Decimal("1334.35"),
            date(2024, 10, 28),
        ),
        Lot(
            AssetType.MUTUAL_FUND,
            "120716",
            Decimal("12.345"),
            Decimal("150.5"),
            date(2023, 1, 2),
        ),
    ]


def test_symbol_with_ampersand_is_accepted(tmp_path: Path) -> None:
    portfolio_path = write_portfolio(tmp_path, "EQUITY,M&M,5,1500,2022-01-03\n")

    lots = load_portfolio(portfolio_path, as_of=AS_OF)

    assert lots[0].identifier == "M&M"


@pytest.mark.parametrize(
    ("row", "expected_message"),
    [
        ("BOND,RELIANCE,10,100,2024-01-01", "unknown asset_type"),
        ("EQUITY,RELIANCE LTD,10,100,2024-01-01", "invalid identifier"),
        ("MUTUAL_FUND,ABC,10,100,2024-01-01", "invalid identifier"),
        ("EQUITY,RELIANCE,-1,100,2024-01-01", "quantity must be positive"),
        ("EQUITY,RELIANCE,10.5,100,2024-01-01", "whole number of shares"),
        ("EQUITY,RELIANCE,10,0,2024-01-01", "purchase_price_inr must be positive"),
        ("EQUITY,RELIANCE,10,100,2027-01-01", "is after"),
        ("EQUITY,RELIANCE,10,100,01/02/2024", "Invalid isoformat"),
        ("EQUITY,RELIANCE,ten,100,2024-01-01", "Not a decimal amount"),
        (
            "EQUITY,RELIANCE,10",
            "missing value for purchase_price_inr, purchase_date",
        ),
    ],
)
def test_invalid_row_is_rejected_with_row_number(
    tmp_path: Path, row: str, expected_message: str
) -> None:
    portfolio_path = write_portfolio(tmp_path, row + "\n")

    with pytest.raises(PortfolioValidationError, match=expected_message) as error:
        load_portfolio(portfolio_path, as_of=AS_OF)

    assert str(error.value).startswith("Row 2:")


def test_missing_column_is_rejected(tmp_path: Path) -> None:
    portfolio_path = tmp_path / "portfolio.csv"
    portfolio_path.write_text("asset_type,identifier,quantity\n", encoding="utf-8")

    with pytest.raises(PortfolioValidationError, match="missing columns"):
        load_portfolio(portfolio_path, as_of=AS_OF)


def test_portfolio_without_lots_is_rejected(tmp_path: Path) -> None:
    portfolio_path = write_portfolio(tmp_path, "")

    with pytest.raises(PortfolioValidationError, match="has no lots"):
        load_portfolio(portfolio_path, as_of=AS_OF)
