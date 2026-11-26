import json
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest

from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    MissingSourceFileError,
    build_tables,
    download_single_file,
    find_portfolio_data_problems,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, Lot
from tests.fakes import FakeHttpClient, FakeResponse, make_zip

LEGACY_BHAVCOPY = (
    "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,"
    "TIMESTAMP,TOTALTRADES,ISIN,\n"
    "TCS,EQ,2000,2010,1990,2005.5,2005,1999,1000,1,10-JAN-2019,10,INE467B01029,\n"
)
INDEX_FILE = (
    "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
    "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),"
    "P/E,P/B,Div Yield\n"
    "Nifty 50,10-01-2019,10800,10850,10750,10821.6,1,1,1,1,27.1,3.4,1.2\n"
)
BEFORE_BONUS, EX_DATE = date(2024, 10, 25), date(2024, 10, 28)


def make_lot(asset_type: AssetType, identifier: str) -> Lot:
    return Lot(asset_type, identifier, Decimal("1"), Decimal("100"), date(2024, 1, 1))


def make_price_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [BEFORE_BONUS, EX_DATE],
            "symbol": ["RELIANCE", "RELIANCE"],
            "close_paise": [265570, 133435],
        }
    )


def write_nav_file(paths: DataPaths, scheme_code: str) -> None:
    payload = {
        "meta": {"scheme_code": int(scheme_code), "scheme_name": "Test Fund"},
        "data": [{"date": "25-11-2026", "nav": "10.5"}],
    }
    paths.nav_path(scheme_code).parent.mkdir(parents=True)
    paths.nav_path(scheme_code).write_text(json.dumps(payload), encoding="utf-8")


def test_build_tables_writes_readable_price_and_index_tables(tmp_path: Path) -> None:
    paths = DataPaths(tmp_path)
    bhavcopy_path = paths.raw_dir / "bhavcopy" / "2019" / "cm_20190110.zip"
    index_path = paths.raw_dir / "indices" / "2019" / "ind_20190110.csv"
    bhavcopy_path.parent.mkdir(parents=True)
    index_path.parent.mkdir(parents=True)
    bhavcopy_path.write_bytes(make_zip(LEGACY_BHAVCOPY))
    index_path.write_text(INDEX_FILE, encoding="utf-8")

    build_tables(paths)

    prices = read_cached_table(paths.equity_prices_path)
    index_closes = read_cached_table(paths.index_closes_path)
    assert prices[["trade_date", "symbol", "close_paise"]].to_dict("records") == [
        {"trade_date": date(2019, 1, 10), "symbol": "TCS", "close_paise": 200550}
    ]
    assert index_closes["close"].tolist() == [10821.6]


def test_build_tables_without_downloads_raises(tmp_path: Path) -> None:
    with pytest.raises(MissingSourceFileError, match="download"):
        build_tables(DataPaths(tmp_path))


def test_reading_an_unbuilt_table_raises(tmp_path: Path) -> None:
    with pytest.raises(MissingSourceFileError, match="not built"):
        read_cached_table(DataPaths(tmp_path).equity_prices_path)


def test_download_single_file_raises_when_source_has_no_file(tmp_path: Path) -> None:
    url = "https://example.test/list.csv"
    client = FakeHttpClient({url: [FakeResponse(404)]})

    with pytest.raises(MissingSourceFileError):
        download_single_file(client, url, tmp_path / "list.csv")


def test_portfolio_with_adjusted_prices_and_navs_has_no_problems(
    tmp_path: Path,
) -> None:
    paths = DataPaths(tmp_path)
    write_nav_file(paths, "120716")
    lots = [
        make_lot(AssetType.EQUITY, "RELIANCE"),
        make_lot(AssetType.MUTUAL_FUND, "120716"),
    ]
    bonus = CorporateAction("RELIANCE", EX_DATE, ActionKind.BONUS, Fraction(1, 2))

    problems = find_portfolio_data_problems(
        lots, paths, price_table=make_price_table(), actions=[bonus]
    )

    assert problems == []


def test_every_data_problem_is_reported(tmp_path: Path) -> None:
    lots = [
        make_lot(AssetType.EQUITY, "RELIANCE"),
        make_lot(AssetType.MUTUAL_FUND, "120716"),
    ]

    problems = find_portfolio_data_problems(
        lots, DataPaths(tmp_path), price_table=make_price_table(), actions=[]
    )

    assert problems == [
        "RELIANCE: unexplained -50% move on 2024-10-28",
        "NAV history for 120716 not downloaded",
    ]


def test_stock_missing_from_price_table_is_reported(tmp_path: Path) -> None:
    lots = [make_lot(AssetType.EQUITY, "UNKNOWN")]

    problems = find_portfolio_data_problems(
        lots, DataPaths(tmp_path), price_table=make_price_table(), actions=[]
    )

    assert problems == ["No NSE prices for: ['UNKNOWN']"]
