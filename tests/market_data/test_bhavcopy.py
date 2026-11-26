from datetime import date

import pytest

from portfolio_intel.market_data.bhavcopy import (
    BhavcopyFormatError,
    bhavcopy_url,
    parse_bhavcopy,
)
from portfolio_intel.money import InvalidAmountError
from tests.fakes import make_zip

LEGACY_CSV = (
    "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,"
    "TIMESTAMP,TOTALTRADES,ISIN,\n"
    "RELIANCE,EQ,1100,1120.5,1095.05,1110.25,1110,1098,500000,1,10-JAN-2019,10,"
    "INE002A01018,\n"
    "SOMEBOND,N1,1000,1000,1000,1000,1000,1000,5,1,10-JAN-2019,1,INE000000000,\n"
)
UDIFF_CSV = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
    "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,"
    "LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,"
    "TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,"
    "Rsvd3,Rsvd4\n"
    "2024-10-28,2024-10-28,CM,NSE,STK,2885,INE002A01018,RELIANCE,EQ,,,,,"
    "RELIANCE INDUSTRIES LTD,1330,1340,1320.1,1334.35,1334,2655.7,,1334.35,,,"
    "9000000,1,1,F1,1,,,,,\n"
)


@pytest.mark.parametrize(
    ("trade_date", "expected_url"),
    [
        (
            date(2019, 1, 10),
            "https://nsearchives.nseindia.com/content/historical/EQUITIES/2019/JAN/"
            "cm10JAN2019bhav.csv.zip",
        ),
        (
            date(2024, 7, 5),
            "https://nsearchives.nseindia.com/content/historical/EQUITIES/2024/JUL/"
            "cm05JUL2024bhav.csv.zip",
        ),
        (
            date(2024, 7, 8),
            "https://nsearchives.nseindia.com/content/cm/"
            "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip",
        ),
    ],
)
def test_url_switches_format_on_8_july_2024(
    trade_date: date, expected_url: str
) -> None:
    url = bhavcopy_url(trade_date)

    assert url == expected_url


def test_legacy_format_is_parsed_and_non_equity_series_dropped() -> None:
    prices = parse_bhavcopy(make_zip(LEGACY_CSV))

    assert prices.to_dict("records") == [
        {
            "trade_date": date(2019, 1, 10),
            "symbol": "RELIANCE",
            "series": "EQ",
            "isin": "INE002A01018",
            "open_paise": 110000,
            "high_paise": 112050,
            "low_paise": 109505,
            "close_paise": 111025,
            "volume": 500000,
        }
    ]


def test_udiff_format_is_parsed_into_the_same_schema() -> None:
    prices = parse_bhavcopy(make_zip(UDIFF_CSV))

    assert prices.to_dict("records") == [
        {
            "trade_date": date(2024, 10, 28),
            "symbol": "RELIANCE",
            "series": "EQ",
            "isin": "INE002A01018",
            "open_paise": 133000,
            "high_paise": 134000,
            "low_paise": 132010,
            "close_paise": 133435,
            "volume": 9000000,
        }
    ]


def test_legacy_two_digit_year_is_parsed() -> None:
    # NSE's file for 13 July 2020 writes its date as "13-Jul-20".
    csv_text = LEGACY_CSV.replace("10-JAN-2019", "13-Jul-20")

    prices = parse_bhavcopy(make_zip(csv_text))

    assert set(prices["trade_date"]) == {date(2020, 7, 13)}


def test_unrecognised_trade_date_raises() -> None:
    csv_text = LEGACY_CSV.replace("10-JAN-2019", "2019/01/10")

    with pytest.raises(BhavcopyFormatError, match="Unrecognised trade date"):
        parse_bhavcopy(make_zip(csv_text))


def test_unknown_columns_raise_format_error() -> None:
    with pytest.raises(BhavcopyFormatError, match="Unrecognised"):
        parse_bhavcopy(make_zip("A,B\n1,2\n"))


def test_stock_listed_twice_in_one_day_raises() -> None:
    duplicated_row = LEGACY_CSV.splitlines()[1] + "\n"

    with pytest.raises(BhavcopyFormatError, match="listed twice"):
        parse_bhavcopy(make_zip(LEGACY_CSV + duplicated_row))


def test_price_with_fractional_paise_raises() -> None:
    malformed = LEGACY_CSV.replace("1110.25", "1110.255")

    with pytest.raises(InvalidAmountError):
        parse_bhavcopy(make_zip(malformed))
