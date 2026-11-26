"""Cache NSE daily archive files (one file per trading day) on local disk."""

import logging
import time
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path

from portfolio_intel.market_data.http_fetch import (
    HttpClient,
    fetch_bytes,
    save_download,
)

logger = logging.getLogger(__name__)

ARCHIVE_BASE_URL = "https://nsearchives.nseindia.com/content"

# NSE can publish a day's file late, so a missing file is only treated as a
# holiday once the day is safely in the past.
PUBLICATION_GRACE_DAYS = 3


def iterate_weekdays(start: date, end: date) -> Iterator[date]:
    """Yield Monday-to-Friday dates from start to end, inclusive.

    Rare weekend special sessions (for example a Budget-day Saturday) are not
    covered; that limitation is documented in the README.
    """
    current = start
    while current <= end:
        if current.weekday() < 5:
            yield current
        current += timedelta(days=1)


def absence_marker_path(raw_path: Path) -> Path:
    """Path of the marker recording that NSE has no file for that day."""
    return raw_path.with_name(raw_path.name + ".absent")


def fetch_daily_file(
    client: HttpClient,
    *,
    url: str,
    raw_path: Path,
    trade_date: date,
    today: date,
) -> Path | None:
    """Return the cached raw file for one day, downloading it if needed.

    Returns None when NSE publishes no file for the day, which means the
    exchange was closed.
    """
    if raw_path.exists():
        return raw_path
    if absence_marker_path(raw_path).exists():
        return None

    body = fetch_bytes(client, url)

    if body is None:
        # Remember holidays so they are not requested again, but only for days
        # old enough that a late publication is no longer possible.
        if (today - trade_date).days > PUBLICATION_GRACE_DAYS:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            absence_marker_path(raw_path).touch()
        return None

    save_download(raw_path, body)
    return raw_path


def download_daily_files(
    client: HttpClient,
    *,
    start: date,
    end: date,
    today: date,
    url_for_date: Callable[[date], str],
    raw_path_for_date: Callable[[date], Path],
    pause_seconds: float,
) -> int:
    """Download every missing daily file in a date range and return how many exist.

    Already cached files are skipped, so an interrupted run can simply be
    restarted. The pause keeps the request rate polite towards NSE.
    """
    available_count = 0
    for trade_date in iterate_weekdays(start, end):
        raw_path = raw_path_for_date(trade_date)
        was_cached = raw_path.exists() or absence_marker_path(raw_path).exists()

        stored_path = fetch_daily_file(
            client,
            url=url_for_date(trade_date),
            raw_path=raw_path,
            trade_date=trade_date,
            today=today,
        )
        if stored_path is not None:
            available_count += 1

        if not was_cached:
            logger.info("Fetched %s for %s", raw_path.name, trade_date)
            time.sleep(pause_seconds)

    return available_count
