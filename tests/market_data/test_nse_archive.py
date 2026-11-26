from datetime import date
from pathlib import Path

from portfolio_intel.market_data.nse_archive import (
    absence_marker_path,
    download_daily_files,
    fetch_daily_file,
    iterate_weekdays,
)
from tests.fakes import FakeHttpClient, FakeResponse

URL = "https://example.test/day.zip"
TODAY = date(2026, 11, 25)


def test_iterate_weekdays_skips_the_weekend() -> None:
    friday, monday = date(2026, 11, 20), date(2026, 11, 23)

    days = list(iterate_weekdays(friday, monday))

    assert days == [friday, monday]


def test_downloaded_file_is_stored_and_reused(tmp_path: Path) -> None:
    client = FakeHttpClient({URL: [FakeResponse(200, b"zip-bytes")]})
    raw_path = tmp_path / "2026" / "day.zip"

    first = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=date(2026, 11, 20), today=TODAY
    )
    second = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=date(2026, 11, 20), today=TODAY
    )

    assert first == second == raw_path
    assert raw_path.read_bytes() == b"zip-bytes"
    assert client.requested_urls == [URL]


def test_old_missing_day_is_remembered_as_a_holiday(tmp_path: Path) -> None:
    client = FakeHttpClient({URL: [FakeResponse(404)]})
    raw_path = tmp_path / "day.zip"
    holiday = date(2026, 10, 2)

    first = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=holiday, today=TODAY
    )
    second = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=holiday, today=TODAY
    )

    assert first is None and second is None
    assert absence_marker_path(raw_path).exists()
    assert client.requested_urls == [URL]


def test_recent_missing_day_is_requested_again_later(tmp_path: Path) -> None:
    client = FakeHttpClient({URL: [FakeResponse(404), FakeResponse(200, b"late")]})
    raw_path = tmp_path / "day.zip"
    yesterday = date(2026, 11, 24)

    first = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=yesterday, today=TODAY
    )
    second = fetch_daily_file(
        client, url=URL, raw_path=raw_path, trade_date=yesterday, today=TODAY
    )

    assert first is None
    assert second == raw_path
    assert not absence_marker_path(raw_path).exists()


def test_download_daily_files_counts_trading_days(tmp_path: Path) -> None:
    friday, monday = date(2026, 11, 20), date(2026, 11, 23)
    client = FakeHttpClient(
        {
            f"https://example.test/{friday}": [FakeResponse(200, b"friday")],
            f"https://example.test/{monday}": [FakeResponse(404)],
        }
    )

    available_count = download_daily_files(
        client,
        start=friday,
        end=monday,
        today=TODAY,
        url_for_date=lambda day: f"https://example.test/{day}",
        raw_path_for_date=lambda day: tmp_path / f"{day}.zip",
        pause_seconds=0,
    )

    assert available_count == 1
    assert (tmp_path / f"{friday}.zip").read_bytes() == b"friday"
