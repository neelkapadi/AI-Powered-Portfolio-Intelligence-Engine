import math
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from portfolio_intel.market_data.indices import (
    IndexFileFormatError,
    MissingIndexError,
    index_close_raw_path,
    index_close_trade_date,
    index_close_url,
    parse_index_closes,
    select_index_closes,
)

NOV_20 = date(2026, 11, 20)
HEADER = (
    "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
    "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),"
    "P/E,P/B,Div Yield\n"
)


def test_url_uses_day_month_year() -> None:
    url = index_close_url(date(2026, 11, 20))

    assert url == (
        "https://nsearchives.nseindia.com/content/indices/ind_close_all_20112026.csv"
    )


def test_index_file_is_parsed_with_absent_values_as_nan() -> None:
    csv_bytes = (
        HEADER + "Nifty 50,20-11-2026,25368,25808.8,25345.2,25800.6,286.3,1.12,1,1,"
        "21.02,3.17,1.32\n"
        + "Nifty New Index,20-11-2026,100,100,100,101.5,1.5,1.5,-,-,-,-,-\n"
    ).encode()

    closes = parse_index_closes(csv_bytes, trade_date=NOV_20)

    nifty, new_index = closes.to_dict("records")
    assert nifty == {
        "index_name": "Nifty 50",
        "trade_date": date(2026, 11, 20),
        "close": 25800.6,
        "price_to_earnings": 21.02,
        "price_to_book": 3.17,
        "dividend_yield_pct": 1.32,
    }
    assert new_index["close"] == 101.5
    assert math.isnan(new_index["dividend_yield_pct"])


def test_malformed_number_raises_instead_of_becoming_nan() -> None:
    csv_bytes = (
        HEADER + "Nifty 50,20-11-2026,1,1,1,not-a-number,1,1,1,1,1,1,1\n"
    ).encode()

    with pytest.raises(ValueError):
        parse_index_closes(csv_bytes, trade_date=NOV_20)


def test_missing_columns_raise_format_error() -> None:
    with pytest.raises(IndexFileFormatError, match="Missing index columns"):
        parse_index_closes(
            b"Index Name,Index Date\nNifty 50,20-11-2026\n", trade_date=NOV_20
        )


def make_nifty_file(date_text: str) -> bytes:
    return (HEADER + f"Nifty 50,{date_text},1,1,1,17624.05,1,1,1,1,1,1,1\n").encode()


def test_file_with_day_and_month_swapped_is_assigned_its_trading_day() -> None:
    # NSE's file for 10 April 2023 writes the date as 04-10-2023.
    april_10 = date(2023, 4, 10)

    closes = parse_index_closes(make_nifty_file("04-10-2023"), trade_date=april_10)

    assert closes["trade_date"].tolist() == [april_10]


def test_file_for_another_day_raises() -> None:
    with pytest.raises(IndexFileFormatError, match="contains dates like"):
        parse_index_closes(make_nifty_file("21-11-2026"), trade_date=NOV_20)


def test_trading_day_is_read_from_the_raw_file_name() -> None:
    raw_path = index_close_raw_path(Path("data/raw"), date(2023, 4, 10))

    trade_date = index_close_trade_date(raw_path)

    assert trade_date == date(2023, 4, 10)


def make_index_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "index_name": ["Nifty 50", "Nifty 500", "Nifty 50"],
            "trade_date": [NOV_20, NOV_20, date(2026, 11, 19)],
            "close": [25800.6, 23500.0, 25514.3],
        }
    )


def test_selected_index_closes_have_one_column_per_name_by_date() -> None:
    closes = select_index_closes(make_index_table(), ["Nifty 500", "Nifty 50"])

    assert list(closes.columns) == ["Nifty 500", "Nifty 50"]
    assert closes.index.tolist() == [date(2026, 11, 19), NOV_20]
    assert closes["Nifty 50"].tolist() == [25514.3, 25800.6]


def test_unknown_index_name_raises() -> None:
    with pytest.raises(MissingIndexError, match="Nifty 51"):
        select_index_closes(make_index_table(), ["Nifty 51"])
