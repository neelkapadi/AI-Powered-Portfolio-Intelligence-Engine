"""Mutual fund holdings from the curated monthly disclosure file.

``data/reference/fund_holdings_<month>.csv`` is built by
``scripts/build_fund_holdings.py`` from each fund house's official monthly
portfolio. Securities are identified by ISIN and matched to NSE symbols with
the ISINs in the bhavcopy, so differences in company names cannot break a match.
"""

import re
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = (
    "scheme_code",
    "scheme_name",
    "as_of",
    "isin",
    "instrument_name",
    "weight_pct",
)
ISIN_PATTERN = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")
# Securities with ISINs may not exceed the fund's net assets (allowing rounding).
MAXIMUM_FUND_TOTAL_PCT = 101.0


class FundHoldingsFormatError(ValueError):
    """The fund holdings file is malformed or its weights do not add up."""


def load_fund_holdings(csv_path: Path) -> pd.DataFrame:
    """Load and validate fund holdings, with ``weight`` as a fraction of net assets.

    Raises:
        FundHoldingsFormatError: Columns are missing, an ISIN or weight is
            invalid, or one fund's weights add up to more than its assets.
    """
    holdings = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing_columns = set(REQUIRED_COLUMNS) - set(holdings.columns)
    if missing_columns:
        raise FundHoldingsFormatError(f"Missing columns: {sorted(missing_columns)}")

    bad_isins = sorted(
        isin for isin in set(holdings["isin"]) if not ISIN_PATTERN.fullmatch(isin)
    )
    if bad_isins:
        raise FundHoldingsFormatError(f"Invalid ISINs: {bad_isins[:5]}")

    weights_pct = pd.to_numeric(holdings["weight_pct"])
    if ((weights_pct < 0) | (weights_pct > 100)).any():
        raise FundHoldingsFormatError("Weights must be between 0 and 100 percent")

    # A fund cannot hold more than all of its assets.
    totals = weights_pct.groupby(holdings["scheme_code"]).sum()
    over_allocated = totals[totals > MAXIMUM_FUND_TOTAL_PCT]
    if not over_allocated.empty:
        raise FundHoldingsFormatError(
            f"Weights exceed net assets for schemes: {list(over_allocated.index)}"
        )

    holdings["weight"] = weights_pct / 100
    return holdings[
        ["scheme_code", "scheme_name", "as_of", "isin", "instrument_name", "weight"]
    ]


def isin_to_symbol(price_table: pd.DataFrame) -> dict[str, str]:
    """Map each ISIN in the bhavcopy to the NSE symbol it last traded under."""
    latest = price_table.sort_values("trade_date").drop_duplicates("isin", keep="last")
    return dict(zip(latest["isin"], latest["symbol"], strict=True))


def fund_names(fund_holdings: pd.DataFrame) -> dict[str, str]:
    """Scheme name for each scheme code in the holdings file."""
    unique = fund_holdings.drop_duplicates("scheme_code")
    return dict(zip(unique["scheme_code"], unique["scheme_name"], strict=True))
