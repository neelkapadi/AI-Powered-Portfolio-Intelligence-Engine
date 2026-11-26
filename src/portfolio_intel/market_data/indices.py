"""Parse NSE's daily index closing file (all Nifty indices for one day).

Index levels are used only as statistical benchmarks, so they are float64.
NSE writes a dash for values it does not publish, which becomes NaN here.
"""

import io
import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from portfolio_intel.market_data.nse_archive import ARCHIVE_BASE_URL

logger = logging.getLogger(__name__)

FILE_DATE_FORMAT = "%d-%m-%Y"
SWAPPED_FILE_DATE_FORMAT = "%m-%d-%Y"

SOURCE_COLUMNS = {
    "Index Name": "index_name",
    "Index Date": "trade_date",
    "Closing Index Value": "close",
    "P/E": "price_to_earnings",
    "P/B": "price_to_book",
    "Div Yield": "dividend_yield_pct",
}
NUMERIC_COLUMNS = ("close", "price_to_earnings", "price_to_book", "dividend_yield_pct")
ABSENT_MARKERS = frozenset({"-", ""})


class IndexFileFormatError(ValueError):
    """An index closing file has missing columns or belongs to another day."""


def index_close_url(trade_date: date) -> str:
    """NSE archive URL of the index closing file for a trading day."""
    return f"{ARCHIVE_BASE_URL}/indices/ind_close_all_{trade_date:%d%m%Y}.csv"


def index_close_raw_path(raw_dir: Path, trade_date: date) -> Path:
    """Where the original index closing file for a trading day is kept."""
    return raw_dir / "indices" / f"{trade_date:%Y}" / f"ind_{trade_date:%Y%m%d}.csv"


def index_close_trade_date(raw_path: Path) -> date:
    """Trading day of a raw file, read from the name ``index_close_raw_path`` gave it."""
    return datetime.strptime(raw_path.stem, "ind_%Y%m%d").date()


def file_dates_match(date_texts: pd.Series, date_format: str, trade_date: date) -> bool:
    """True when every date in the file, read with one format, is the trading day."""
    try:
        parsed = pd.to_datetime(date_texts, format=date_format).dt.date
    except ValueError:
        return False
    return bool((parsed == trade_date).all())


def parse_index_closes(csv_bytes: bytes, *, trade_date: date) -> pd.DataFrame:
    """Parse one index closing file for a known trading day into one row per index.

    NSE wrote a few files (6, 10 and 11 April 2023) with day and month swapped,
    so the date inside the file is checked against the day it was published
    for rather than trusted.

    Raises:
        IndexFileFormatError: Columns are missing, or the file's dates belong to
            a different day even after allowing for the swap.
    """
    raw = pd.read_csv(io.BytesIO(csv_bytes), dtype=str, keep_default_na=False)
    raw.columns = [str(column).strip() for column in raw.columns]

    missing_columns = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise IndexFileFormatError(f"Missing index columns: {sorted(missing_columns)}")

    closes = raw[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
    closes["index_name"] = closes["index_name"].str.strip()

    # Accept the documented day-month swap only when it lands exactly on the day.
    date_texts = closes["trade_date"].str.strip()
    if not file_dates_match(date_texts, FILE_DATE_FORMAT, trade_date):
        if not file_dates_match(date_texts, SWAPPED_FILE_DATE_FORMAT, trade_date):
            raise IndexFileFormatError(
                f"Index file for {trade_date} contains dates like "
                f"{date_texts.iloc[0]!r}"
            )
        logger.warning("Index file for %s has day and month swapped", trade_date)
    closes["trade_date"] = trade_date

    # Values NSE leaves as "-" or blank are absent, not zero; anything else must
    # be a number, so malformed values still raise.
    for column in NUMERIC_COLUMNS:
        text = closes[column].str.strip()
        is_absent = text.isin(ABSENT_MARKERS)
        closes[column] = pd.to_numeric(text.where(~is_absent, None))

    return closes.reset_index(drop=True)


class MissingIndexError(LookupError):
    """Requested indices do not appear in the index table."""


def select_index_closes(index_table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Closing levels with one column per index name and one row per trading day.

    Raises:
        MissingIndexError: Some names never appear in the table.
    """
    missing_names = sorted(set(names) - set(index_table["index_name"]))
    if missing_names:
        raise MissingIndexError(f"No index closes for: {missing_names}")

    selected = index_table[index_table["index_name"].isin(names)]
    closes = selected.pivot(index="trade_date", columns="index_name", values="close")
    return closes.sort_index()[names]
