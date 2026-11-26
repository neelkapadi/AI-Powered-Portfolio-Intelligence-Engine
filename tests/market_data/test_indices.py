import math
from datetime import date

import pytest

from portfolio_intel.market_data.indices import (
    IndexFileFormatError,
    index_close_url,
    parse_index_closes,
)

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

    closes = parse_index_closes(csv_bytes)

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
        parse_index_closes(csv_bytes)


def test_missing_columns_raise_format_error() -> None:
    with pytest.raises(IndexFileFormatError, match="Missing index columns"):
        parse_index_closes(b"Index Name,Index Date\nNifty 50,20-11-2026\n")
