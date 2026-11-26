import json
from datetime import date
from decimal import Decimal

import pytest

from portfolio_intel.market_data.nav import (
    NavFormatError,
    parse_nav_history,
    to_nav_series,
)


def make_response(rows: list[dict[str, str]], *, scheme_code: str = "120716") -> bytes:
    payload = {
        "meta": {
            "scheme_code": int(scheme_code),
            "scheme_name": "UTI Nifty 50 Index Fund - Direct Plan - Growth",
        },
        "data": rows,
    }
    return json.dumps(payload).encode()


def test_navs_are_parsed_exactly_and_sorted_oldest_first() -> None:
    response = make_response(
        [
            {"date": "25-11-2026", "nav": "181.90590"},
            {"date": "23-11-2026", "nav": "178.59830"},
        ]
    )

    history = parse_nav_history(response, scheme_code="120716")

    assert history.scheme_name == "UTI Nifty 50 Index Fund - Direct Plan - Growth"
    assert list(history.navs.items()) == [
        (date(2026, 11, 23), Decimal("178.59830")),
        (date(2026, 11, 25), Decimal("181.90590")),
    ]


def test_response_for_another_scheme_raises() -> None:
    response = make_response([{"date": "25-11-2026", "nav": "1"}], scheme_code="999999")

    with pytest.raises(NavFormatError, match="received 999999"):
        parse_nav_history(response, scheme_code="120716")


@pytest.mark.parametrize(
    ("rows", "expected_message"),
    [
        ([], "no NAV data"),
        ([{"date": "2026/11/25", "nav": "10"}], "bad row"),
        ([{"date": "25-11-2026", "nav": "N.A."}], "bad row"),
        ([{"date": "25-11-2026", "nav": "0"}], "non-positive"),
        (
            [{"date": "25-11-2026", "nav": "10"}, {"date": "25-11-2026", "nav": "11"}],
            "conflicting",
        ),
    ],
)
def test_invalid_nav_rows_raise(
    rows: list[dict[str, str]], expected_message: str
) -> None:
    with pytest.raises(NavFormatError, match=expected_message):
        parse_nav_history(make_response(rows), scheme_code="120716")


def test_non_json_response_raises() -> None:
    with pytest.raises(NavFormatError, match="not JSON"):
        parse_nav_history(b"<html>error</html>", scheme_code="120716")


def test_nav_series_is_float_indexed_by_date() -> None:
    history = parse_nav_history(
        make_response([{"date": "23-11-2026", "nav": "178.5983"}]),
        scheme_code="120716",
    )

    series = to_nav_series(history)

    assert series.to_dict() == {date(2026, 11, 23): 178.5983}
    assert series.dtype == "float64"
