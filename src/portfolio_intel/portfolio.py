"""Portfolio input: one row per purchase lot, validated at the file boundary.

Quantities and prices describe the holding as it stands today, the way broker
holding statements report it: after any bonus or split, the quantity is the
current number of shares and the purchase price is per current share.
"""

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from portfolio_intel.money import parse_decimal

REQUIRED_COLUMNS = (
    "asset_type",
    "identifier",
    "quantity",
    "purchase_price_inr",
    "purchase_date",
)
NSE_SYMBOL_PATTERN = re.compile(r"[A-Z0-9&\-]{1,20}")
AMFI_SCHEME_CODE_PATTERN = re.compile(r"\d{5,6}")


class AssetType(StrEnum):
    """Kinds of holdings the engine can analyse."""

    EQUITY = "EQUITY"
    MUTUAL_FUND = "MUTUAL_FUND"


@dataclass(frozen=True)
class Lot:
    """One purchase of a stock (NSE symbol) or fund (AMFI scheme code)."""

    asset_type: AssetType
    identifier: str
    quantity: Decimal
    purchase_price_inr: Decimal
    purchase_date: date


class PortfolioValidationError(ValueError):
    """A portfolio file has a missing column or an invalid row."""


def parse_lot(row: dict[str, str | None], *, row_number: int, as_of: date) -> Lot:
    """Validate one CSV row and convert it into a lot.

    Raises:
        PortfolioValidationError: Any field is missing or invalid; the message
            names the row so the user can fix the file.
    """

    def reject(reason: str) -> PortfolioValidationError:
        return PortfolioValidationError(f"Row {row_number}: {reason}")

    # A short CSV row yields None for its missing fields; treat them as blank.
    fields = {column: (row.get(column) or "").strip() for column in REQUIRED_COLUMNS}
    blank_columns = [column for column in REQUIRED_COLUMNS if not fields[column]]
    if blank_columns:
        raise reject(f"missing value for {', '.join(blank_columns)}")

    asset_type_text = fields["asset_type"].upper()
    if asset_type_text not in AssetType.__members__:
        raise reject(f"unknown asset_type {fields['asset_type']!r}")
    asset_type = AssetType(asset_type_text)

    # Identifiers must match the market data they will be looked up in.
    identifier = fields["identifier"].upper()
    identifier_pattern = (
        NSE_SYMBOL_PATTERN
        if asset_type is AssetType.EQUITY
        else AMFI_SCHEME_CODE_PATTERN
    )
    if not identifier_pattern.fullmatch(identifier):
        raise reject(f"invalid identifier {fields['identifier']!r} for {asset_type}")

    try:
        quantity = parse_decimal(fields["quantity"])
        purchase_price_inr = parse_decimal(fields["purchase_price_inr"])
        purchase_date = date.fromisoformat(fields["purchase_date"])
    except ValueError as exc:  # includes InvalidAmountError
        raise reject(str(exc)) from exc

    if quantity <= 0:
        raise reject("quantity must be positive")
    if asset_type is AssetType.EQUITY and quantity != quantity.to_integral_value():
        raise reject("equity quantity must be a whole number of shares")
    if purchase_price_inr <= 0:
        raise reject("purchase_price_inr must be positive")
    if purchase_date > as_of:
        raise reject(f"purchase_date {purchase_date} is after {as_of}")

    return Lot(
        asset_type=asset_type,
        identifier=identifier,
        quantity=quantity,
        purchase_price_inr=purchase_price_inr,
        purchase_date=purchase_date,
    )


def parse_portfolio(
    lines: Iterable[str], *, source_name: str, as_of: date
) -> list[Lot]:
    """Validate every lot in portfolio CSV text (one string per line).

    Raises:
        PortfolioValidationError: The text is empty, lacks a column or has an
            invalid row.
    """
    reader = csv.DictReader(lines)
    missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
    if missing_columns:
        raise PortfolioValidationError(
            f"{source_name} is missing columns: {sorted(missing_columns)}"
        )
    # Data rows start on line 2, after the header.
    lots = [
        parse_lot(row, row_number=row_number, as_of=as_of)
        for row_number, row in enumerate(reader, start=2)
    ]
    if not lots:
        raise PortfolioValidationError(f"{source_name} has no lots")
    return lots


def load_portfolio(csv_path: Path, *, as_of: date) -> list[Lot]:
    """Load and validate every lot in a portfolio CSV file.

    Raises:
        PortfolioValidationError: As for ``parse_portfolio``.
    """
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        return parse_portfolio(csv_file, source_name=csv_path.name, as_of=as_of)
