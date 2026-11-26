"""Parse NSE's daily index closing file (all Nifty indices for one day).

Index levels are used only as statistical benchmarks, so they are float64.
NSE writes a dash for values it does not publish, which becomes NaN here.
"""

import io
from datetime import date
from pathlib import Path

import pandas as pd

from portfolio_intel.market_data.nse_archive import ARCHIVE_BASE_URL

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
    """An index closing file does not have the expected columns."""


def index_close_url(trade_date: date) -> str:
    """NSE archive URL of the index closing file for a trading day."""
    return f"{ARCHIVE_BASE_URL}/indices/ind_close_all_{trade_date:%d%m%Y}.csv"


def index_close_raw_path(raw_dir: Path, trade_date: date) -> Path:
    """Where the original index closing file for a trading day is kept."""
    return raw_dir / "indices" / f"{trade_date:%Y}" / f"ind_{trade_date:%Y%m%d}.csv"


def parse_index_closes(csv_bytes: bytes) -> pd.DataFrame:
    """Parse one index closing file into one row per index.

    Raises:
        IndexFileFormatError: Expected columns are missing.
    """
    raw = pd.read_csv(io.BytesIO(csv_bytes), dtype=str, keep_default_na=False)
    raw.columns = [str(column).strip() for column in raw.columns]

    missing_columns = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise IndexFileFormatError(f"Missing index columns: {sorted(missing_columns)}")

    closes = raw[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
    closes["index_name"] = closes["index_name"].str.strip()
    closes["trade_date"] = pd.to_datetime(
        closes["trade_date"].str.strip(), format="%d-%m-%Y"
    ).dt.date

    # Values NSE leaves as "-" or blank are absent, not zero; anything else must
    # be a number, so malformed values still raise.
    for column in NUMERIC_COLUMNS:
        text = closes[column].str.strip()
        is_absent = text.isin(ABSENT_MARKERS)
        closes[column] = pd.to_numeric(text.where(~is_absent, None))

    return closes.reset_index(drop=True)
