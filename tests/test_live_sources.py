"""Live checks against the real public sources.

Run explicitly with ``uv run pytest -m integration``. They need internet access
and are excluded from the default test run.
"""

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
import requests

from portfolio_intel.market_data.bhavcopy import bhavcopy_url, parse_bhavcopy
from portfolio_intel.market_data.http_fetch import fetch_bytes
from portfolio_intel.market_data.indices import index_close_url, parse_index_closes
from portfolio_intel.market_data.nav import nav_history_url, parse_nav_history
from portfolio_intel.market_data.sectors import NIFTY_500_LIST_URL, parse_nifty_500_list

pytestmark = pytest.mark.integration

UTI_NIFTY_50_DIRECT_GROWTH = "120716"
UTI_AMC_CODE = "28"
AMFI_HISTORY_URL = (
    "https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx"
    "?mf={amc_code}&tp=1&frmdt={start:%d-%b-%Y}&todt={end:%d-%b-%Y}"
)


@pytest.fixture
def session() -> requests.Session:
    client = requests.Session()
    client.headers["User-Agent"] = "portfolio-intel tests"
    return client


def download(session: requests.Session, url: str) -> bytes:
    body = fetch_bytes(session, url)
    assert body is not None, f"Source has no file at {url}"
    return body


@pytest.mark.parametrize("trade_date", [date(2024, 7, 5), date(2024, 10, 28)])
def test_bhavcopy_in_both_formats_contains_reliance(
    session: requests.Session, trade_date: date
) -> None:
    body = download(session, bhavcopy_url(trade_date))

    prices = parse_bhavcopy(body)

    assert "RELIANCE" in set(prices["symbol"])
    assert set(prices["trade_date"]) == {trade_date}


def test_index_file_contains_benchmarks(session: requests.Session) -> None:
    body = download(session, index_close_url(date(2026, 11, 20)))

    closes = parse_index_closes(body, trade_date=date(2026, 11, 20))

    assert {"Nifty 50", "Nifty 500"} <= set(closes["index_name"])


def test_nifty_500_list_has_about_500_constituents(session: requests.Session) -> None:
    constituents = parse_nifty_500_list(download(session, NIFTY_500_LIST_URL))

    assert 490 <= len(constituents) <= 510


def test_mirror_navs_match_amfi_official_navs(session: requests.Session) -> None:
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=14)
    mirror = parse_nav_history(
        download(session, nav_history_url(UTI_NIFTY_50_DIRECT_GROWTH)),
        scheme_code=UTI_NIFTY_50_DIRECT_GROWTH,
    )
    amfi_text = download(
        session, AMFI_HISTORY_URL.format(amc_code=UTI_AMC_CODE, start=start, end=end)
    ).decode("utf-8", errors="replace")

    # AMFI rows: code;name;plan;option;isin;isin;nav;date (dd-Mon-yyyy).
    official_navs: dict[date, Decimal] = {}
    for line in amfi_text.splitlines():
        fields = line.split(";")
        if len(fields) == 8 and fields[0] == UTI_NIFTY_50_DIRECT_GROWTH:
            nav_date = datetime.strptime(fields[7].strip(), "%d-%b-%Y").date()
            official_navs[nav_date] = Decimal(fields[6])

    common_dates = sorted(set(official_navs) & set(mirror.navs))
    assert common_dates, "No overlapping NAV dates between AMFI and the mirror"
    for nav_date in common_dates:
        assert mirror.navs[nav_date] == official_navs[nav_date]
