"""Parse NSE equity bhavcopy files (daily closing prices for every listed stock).

NSE changed the file format on 8 July 2024 (UDiFF common bhavcopy). Both
formats are mapped to one schema: one row per stock per trading day, with
prices in whole paise. Prices are raw; split and bonus adjustment happens in
``price_history``.
"""

import io
import zipfile
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from portfolio_intel.market_data.nse_archive import ARCHIVE_BASE_URL
from portfolio_intel.money import parse_paise

UDIFF_FORMAT_START = date(2024, 7, 8)
UDIFF_DATE_FORMATS = ("%Y-%m-%d",)
# Legacy files use "10-JAN-2019"; at least one (13 July 2020) uses "13-Jul-20".
LEGACY_DATE_FORMATS = ("%d-%b-%Y", "%d-%b-%y")
MONTH_ABBREVIATIONS = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)  # fmt: skip

# Main-board series; BE is trade-for-trade, which a stock can move into and out of.
EQUITY_SERIES = frozenset({"EQ", "BE"})

PRICE_COLUMNS = ("open_paise", "high_paise", "low_paise", "close_paise")
OUTPUT_COLUMNS = ("trade_date", "symbol", "series", "isin", *PRICE_COLUMNS, "volume")

LEGACY_COLUMNS = {
    "TIMESTAMP": "trade_date",
    "SYMBOL": "symbol",
    "SERIES": "series",
    "ISIN": "isin",
    "OPEN": "open_paise",
    "HIGH": "high_paise",
    "LOW": "low_paise",
    "CLOSE": "close_paise",
    "TOTTRDQTY": "volume",
}
UDIFF_COLUMNS = {
    "TradDt": "trade_date",
    "TckrSymb": "symbol",
    "SctySrs": "series",
    "ISIN": "isin",
    "OpnPric": "open_paise",
    "HghPric": "high_paise",
    "LwPric": "low_paise",
    "ClsPric": "close_paise",
    "TtlTradgVol": "volume",
}


class BhavcopyFormatError(ValueError):
    """A bhavcopy file does not match either known NSE format."""


def bhavcopy_url(trade_date: date) -> str:
    """NSE archive URL of the equity bhavcopy for a trading day."""
    if trade_date >= UDIFF_FORMAT_START:
        return (
            f"{ARCHIVE_BASE_URL}/cm/"
            f"BhavCopy_NSE_CM_0_0_0_{trade_date:%Y%m%d}_F_0000.csv.zip"
        )
    # Avoid strftime("%b") because its month names depend on the system locale.
    month = MONTH_ABBREVIATIONS[trade_date.month - 1]
    return (
        f"{ARCHIVE_BASE_URL}/historical/EQUITIES/{trade_date:%Y}/{month}/"
        f"cm{trade_date:%d}{month}{trade_date:%Y}bhav.csv.zip"
    )


def bhavcopy_raw_path(raw_dir: Path, trade_date: date) -> Path:
    """Where the original zip for a trading day is kept."""
    return raw_dir / "bhavcopy" / f"{trade_date:%Y}" / f"cm_{trade_date:%Y%m%d}.zip"


def read_zipped_csv(zip_bytes: bytes) -> pd.DataFrame:
    """Read the single CSV inside an NSE zip, keeping every value as text."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        member_names = archive.namelist()
        if len(member_names) != 1:
            raise BhavcopyFormatError(
                f"Expected one file in the zip, found {len(member_names)}"
            )
        with archive.open(member_names[0]) as csv_file:
            return pd.read_csv(csv_file, dtype=str, keep_default_na=False)


def parse_trade_dates(texts: pd.Series, date_formats: Sequence[str]) -> pd.Series:
    """Parse a file's dates with the first known format that fits every row.

    Raises:
        BhavcopyFormatError: No known format fits, so the file is not guessed at.
    """
    stripped = texts.str.strip()
    for date_format in date_formats:
        try:
            return pd.to_datetime(stripped, format=date_format).dt.date
        except ValueError:
            continue
    raise BhavcopyFormatError(f"Unrecognised trade date, e.g. {stripped.iloc[0]!r}")


def parse_bhavcopy(zip_bytes: bytes) -> pd.DataFrame:
    """Parse one bhavcopy zip into the common schema, keeping main-board stocks.

    Raises:
        BhavcopyFormatError: The columns match neither NSE format, or a stock
            appears twice on the same day.
    """
    raw = read_zipped_csv(zip_bytes)
    raw.columns = [str(column).strip() for column in raw.columns]

    # Pick the column mapping from the header rather than trusting the date.
    if set(UDIFF_COLUMNS).issubset(raw.columns):
        column_map, date_formats = UDIFF_COLUMNS, UDIFF_DATE_FORMATS
    elif set(LEGACY_COLUMNS).issubset(raw.columns):
        column_map, date_formats = LEGACY_COLUMNS, LEGACY_DATE_FORMATS
    else:
        raise BhavcopyFormatError(f"Unrecognised bhavcopy columns: {list(raw.columns)}")

    renamed = raw[list(column_map)].rename(columns=column_map)
    for column in ("symbol", "series", "isin"):
        renamed[column] = renamed[column].str.strip()
    stocks = renamed[renamed["series"].isin(EQUITY_SERIES)].copy()

    # Convert prices exactly to paise and volumes to whole shares.
    for column in PRICE_COLUMNS:
        stocks[column] = stocks[column].map(parse_paise).astype("int64")
    stocks["volume"] = stocks["volume"].astype("int64")
    stocks["trade_date"] = parse_trade_dates(stocks["trade_date"], date_formats)

    # One stock should have one row per day; anything else is ambiguous.
    duplicated = stocks["symbol"].duplicated(keep=False)
    if duplicated.any():
        symbols = sorted(set(stocks.loc[duplicated, "symbol"]))
        raise BhavcopyFormatError(f"Stocks listed twice in one day: {symbols[:10]}")

    return stocks[list(OUTPUT_COLUMNS)].reset_index(drop=True)
