import pytest

from portfolio_intel.market_data.sectors import (
    SectorListFormatError,
    parse_nifty_500_list,
)

HEADER = "Company Name,Industry,Symbol,Series,ISIN Code\n"


def test_constituent_list_is_parsed() -> None:
    csv_bytes = (
        HEADER + "Reliance Industries Ltd.,Oil Gas & Consumable Fuels,RELIANCE,EQ,"
        "INE002A01018\n"
    ).encode()

    constituents = parse_nifty_500_list(csv_bytes)

    assert constituents.to_dict("records") == [
        {
            "symbol": "RELIANCE",
            "company_name": "Reliance Industries Ltd.",
            "industry": "Oil Gas & Consumable Fuels",
            "isin": "INE002A01018",
        }
    ]


def test_repeated_symbol_raises() -> None:
    row = "Reliance,Energy,RELIANCE,EQ,INE002A01018\n"

    with pytest.raises(SectorListFormatError, match="listed twice"):
        parse_nifty_500_list((HEADER + row + row).encode())


def test_missing_columns_raise() -> None:
    with pytest.raises(SectorListFormatError, match="Missing columns"):
        parse_nifty_500_list(b"Symbol,Industry\nRELIANCE,Energy\n")
