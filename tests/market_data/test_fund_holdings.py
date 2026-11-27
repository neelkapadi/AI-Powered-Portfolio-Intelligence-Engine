from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from portfolio_intel.market_data.fund_holdings import (
    FundHoldingsFormatError,
    fund_names,
    isin_to_symbol,
    load_fund_holdings,
)

HEADER = "scheme_code,scheme_name,as_of,isin,instrument_name,weight_pct,source_file\n"


def write_holdings(tmp_path: Path, rows: str) -> Path:
    holdings_path = tmp_path / "fund_holdings_2026-10.csv"
    holdings_path.write_text(HEADER + rows, encoding="utf-8")
    return holdings_path


def test_valid_file_loads_with_fraction_weights(tmp_path: Path) -> None:
    holdings_path = write_holdings(
        tmp_path,
        "120716,UTI Nifty 50,2026-10-31,INE040A01034,HDFC Bank,9.9500,f.xlsx\n"
        "120716,UTI Nifty 50,2026-10-31,INE090A01021,ICICI Bank,9.3900,f.xlsx\n",
    )

    holdings = load_fund_holdings(holdings_path)

    assert holdings["weight"].tolist() == pytest.approx([0.0995, 0.0939])


@pytest.mark.parametrize(
    ("rows", "expected_message"),
    [
        ("120716,F,2026-10-31,NOT-AN-ISIN,X,1.0,f\n", "Invalid ISINs"),
        ("120716,F,2026-10-31,INE040A01034,X,-1.0,f\n", "between 0 and 100"),
        (
            "120716,F,2026-10-31,INE040A01034,X,60.0,f\n"
            "120716,F,2026-10-31,INE090A01021,Y,45.0,f\n",
            "exceed net assets",
        ),
    ],
)
def test_invalid_holdings_raise(
    tmp_path: Path, rows: str, expected_message: str
) -> None:
    with pytest.raises(FundHoldingsFormatError, match=expected_message):
        load_fund_holdings(write_holdings(tmp_path, rows))


def test_missing_columns_raise(tmp_path: Path) -> None:
    holdings_path = tmp_path / "holdings.csv"
    holdings_path.write_text(
        "scheme_code,isin\n120716,INE040A01034\n", encoding="utf-8"
    )

    with pytest.raises(FundHoldingsFormatError, match="Missing columns"):
        load_fund_holdings(holdings_path)


def test_isin_maps_to_the_latest_symbol_after_a_rename() -> None:
    price_table = pd.DataFrame(
        {
            "trade_date": [date(2022, 1, 3), date(2024, 1, 3)],
            "symbol": ["OLDNAME", "NEWNAME"],
            "isin": ["INE000A01011", "INE000A01011"],
        }
    )

    mapping = isin_to_symbol(price_table)

    assert mapping == {"INE000A01011": "NEWNAME"}


def test_fund_names_give_one_name_per_scheme(tmp_path: Path) -> None:
    holdings_path = write_holdings(
        tmp_path,
        "120716,UTI Nifty 50,2026-10-31,INE040A01034,HDFC Bank,9.9500,f.xlsx\n"
        "120716,UTI Nifty 50,2026-10-31,INE090A01021,ICICI Bank,9.3900,f.xlsx\n"
        "118825,Mirae Large Cap,2026-10-31,INE090A01021,ICICI Bank,8.0000,g.xlsx\n",
    )

    names = fund_names(load_fund_holdings(holdings_path))

    assert names == {"120716": "UTI Nifty 50", "118825": "Mirae Large Cap"}
