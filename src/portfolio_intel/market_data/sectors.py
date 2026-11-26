"""Map stocks to industries using NSE's published Nifty 500 constituent list.

The list is a current snapshot, so it reflects today's industry labels and
membership, not historical ones.
"""

import io

import pandas as pd

from portfolio_intel.market_data.nse_archive import ARCHIVE_BASE_URL

NIFTY_500_LIST_URL = f"{ARCHIVE_BASE_URL}/indices/ind_nifty500list.csv"
SOURCE_COLUMNS = {
    "Symbol": "symbol",
    "Company Name": "company_name",
    "Industry": "industry",
    "ISIN Code": "isin",
}


class SectorListFormatError(ValueError):
    """The constituent list is malformed or ambiguous."""


def parse_nifty_500_list(csv_bytes: bytes) -> pd.DataFrame:
    """Parse the Nifty 500 list into symbol, company name, industry and ISIN.

    Raises:
        SectorListFormatError: Columns are missing or a symbol appears twice.
    """
    raw = pd.read_csv(io.BytesIO(csv_bytes), dtype=str, keep_default_na=False)
    raw.columns = [str(column).strip() for column in raw.columns]

    missing_columns = set(SOURCE_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise SectorListFormatError(f"Missing columns: {sorted(missing_columns)}")

    constituents = raw[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)
    for column in constituents.columns:
        constituents[column] = constituents[column].str.strip()

    duplicated = constituents["symbol"].duplicated()
    if duplicated.any():
        repeated = sorted(set(constituents.loc[duplicated, "symbol"]))
        raise SectorListFormatError(f"Symbols listed twice: {repeated}")

    return constituents.reset_index(drop=True)
