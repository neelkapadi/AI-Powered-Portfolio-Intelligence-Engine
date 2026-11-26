"""Rebuild data/reference/fund_holdings_2026-10.csv from the fund houses' files.

Usage (needs the ``reference-data`` dependency group):

    uv sync --group reference-data
    uv run python scripts/build_fund_holdings.py

The raw monthly portfolio files are downloaded by hand from each fund house's
website into data/reference/fund_holdings_2026-10/ (see data/reference/README.md).
They are not committed; this script and the CSV it writes are.

Every fund house lays out its file differently, so each fund is described by
where its rows are (file, sheet, optional block heading). Rows are any row with
an ISIN; weights are converted to percent of net assets, because some houses
publish 9.28 and others 0.0928 for the same 9.28%.
"""

import csv
import io
import logging
import re
import sys
import zipfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

AS_OF = "2026-10-31"
RAW_DIR = Path("data/reference/fund_holdings_2026-10")
OUTPUT_PATH = Path("data/reference/fund_holdings_2026-10.csv")
ISIN_PATTERN = re.compile(r"^IN[A-Z0-9]{10}$|^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
WEIGHT_HEADER_PATTERN = re.compile(r"%\s*to\s*(nav|net\s*assets|aum)", re.IGNORECASE)
MARKET_VALUE_HEADER_PATTERN = re.compile(r"market|exposure", re.IGNORECASE)
# A fund's securities with ISINs should cover most of its assets; the rest is
# cash, repo and receivables, which carry no ISIN.
MINIMUM_COVERED_PCT = Decimal("80")
MAXIMUM_COVERED_PCT = Decimal("101")


@dataclass(frozen=True)
class FundSource:
    """Where one fund's holdings sit in the raw files."""

    scheme_code: str
    scheme_name: str
    file_name: str
    sheet: str | int
    zip_member: str | None = None
    block_heading: str | None = None


FUND_SOURCES = (
    FundSource("118955", "HDFC Flexi Cap Fund", "Monthly HDFC Flexi Cap Fund - 31 October 2026.xlsx", 0),
    FundSource("118989", "HDFC Mid Cap Fund", "Monthly HDFC Mid Cap Fund - 31 October 2026.xlsx", 0),
    FundSource("125354", "Axis Small Cap Fund", "Final_Monthly_Portfolio_31_10_2026_53a599066b.xlsx", "AXISSCF"),
    FundSource("122639", "Parag Parikh Flexi Cap Fund", "PPFCF_PPFAS_Monthly_Portfolio_Report_October_31_2026.xlsx", "PPFCF"),
    FundSource("118778", "Nippon India Small Cap Fund", "NIMF-MONTHLY-PORTFOLIO-31-Oct-26.xls", "SC"),
    FundSource("119598", "SBI Large Cap Fund", "All-Schemes-Monthly-Portfolio---as-on-31st-October-2026.xlsx", "SBLUECHIP"),
    FundSource("118825", "Mirae Asset Large Cap Fund", "miiof_oct2026.xlsx", "MIIOF"),
    FundSource(
        "120586",
        "ICICI Prudential Large Cap Fund",
        "Monthly-Portfolio-Disclosure-October-2026.zip",
        0,
        zip_member="ICICI Prudential Large Cap Fund.xlsx",
    ),
    FundSource(
        "120716",
        "UTI Nifty 50 Index Fund",
        "uti_mf_scheme_portfolios_31.10.2026_1.zip",
        0,
        zip_member="Sebi Exposure as on 31 Oct 2026_FINAL.xlsx",
        block_heading="UTI Nifty 50 Index Fund",
    ),
)  # fmt: skip


@dataclass(frozen=True)
class Holding:
    """One security in one fund, with its weight in percent of net assets."""

    scheme_code: str
    scheme_name: str
    isin: str
    instrument_name: str
    weight_pct: Decimal
    source_file: str


class FundFileError(ValueError):
    """A fund's rows cannot be located or do not add up sensibly."""


def read_sheet(source: FundSource) -> pd.DataFrame:
    """Read the fund's sheet as text; zipped files are read in memory only."""
    path = RAW_DIR / source.file_name
    if source.zip_member is None:
        return pd.read_excel(path, sheet_name=source.sheet, header=None, dtype=str)
    with zipfile.ZipFile(path) as archive:
        member_bytes = archive.read(source.zip_member)
    return pd.read_excel(
        io.BytesIO(member_bytes), sheet_name=source.sheet, header=None, dtype=str
    )


def select_block(rows: list[list[str]], heading: str) -> list[list[str]]:
    """Rows between 'SCHEME: <heading>' and 'TOTAL : <heading>' in a multi-fund sheet."""
    joined = [" ".join(row) for row in rows]
    starts = [i for i, text in enumerate(joined) if f"SCHEME: {heading}" in text]
    ends = [i for i, text in enumerate(joined) if f"TOTAL : {heading}" in text]
    if len(starts) != 1 or len(ends) != 1 or ends[0] <= starts[0]:
        raise FundFileError(f"Cannot find exactly one block for {heading!r}")
    return rows[starts[0] : ends[0]]


def clean_instrument_name(name: str) -> str:
    """Drop UTI's 'EQ - ' prefix and trailing footnote symbols from a name."""
    without_prefix = re.sub(r"^EQ\s*-\s*", "", name.strip())
    return re.sub(r"[^\w.)&]+$", "", without_prefix).strip()


def parse_number(text: str) -> Decimal | None:
    """Read '9.28' or '0.0928' as a Decimal; None for a footnote marker.

    Fund houses mark positions below 0.01% with a symbol instead of a number
    (HDFC uses '@', Nippon '$0.00%'); those weights are rebuilt from market value.
    """
    if not re.fullmatch(r"-?\d+(\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation as exc:
        raise FundFileError(f"Unreadable number {text!r}") from exc


def extract_holdings(source: FundSource) -> list[Holding]:
    """Every ISIN row of one fund, with weights scaled to percent of net assets."""
    frame = read_sheet(source).fillna("")
    rows = [[str(cell).strip() for cell in row] for row in frame.to_numpy().tolist()]
    if source.block_heading is not None:
        rows = select_block(rows, source.block_heading)

    # Locate the header row and the ISIN, name and weight columns in it.
    header_index = next(
        (
            i
            for i, row in enumerate(rows)
            if any(cell.upper() == "ISIN" for cell in row)
        ),
        None,
    )
    if header_index is None:
        raise FundFileError(f"{source.scheme_name}: no ISIN header")
    header = [cell.replace("\n", " ") for cell in rows[header_index]]
    isin_column = next(i for i, cell in enumerate(header) if cell.upper() == "ISIN")
    weight_columns = [
        i for i, cell in enumerate(header) if WEIGHT_HEADER_PATTERN.search(cell)
    ]
    value_columns = [
        i for i, cell in enumerate(header) if MARKET_VALUE_HEADER_PATTERN.search(cell)
    ]
    name_columns = [i for i, cell in enumerate(header) if "name" in cell.lower()]
    if len(weight_columns) != 1 or len(value_columns) != 1 or not name_columns:
        raise FundFileError(f"{source.scheme_name}: unexpected header {header}")

    raw: list[tuple[str, str, Decimal | None, Decimal]] = []
    for row in rows[header_index + 1 :]:
        isin = row[isin_column] if isin_column < len(row) else ""
        if not ISIN_PATTERN.match(isin):
            continue
        market_value = parse_number(row[value_columns[0]])
        if market_value is None:
            raise FundFileError(f"{source.scheme_name}: no market value for {isin}")
        weight = parse_number(row[weight_columns[0]].replace("%", ""))
        raw.append(
            (isin, clean_instrument_name(row[name_columns[0]]), weight, market_value)
        )

    # Weight per unit of market value from rows that state both, so marked
    # (below 0.01%) rows can be rebuilt from their market value.
    stated = [(weight, value) for _, _, weight, value in raw if weight is not None]
    weight_per_value = sum((w for w, _ in stated), start=Decimal(0)) / sum(
        (v for _, v in stated), start=Decimal(0)
    )
    filled = [
        (isin, name, weight if weight is not None else value * weight_per_value)
        for isin, name, weight, value in raw
    ]

    # Fractions sum to about 1 and percentages to about 100.
    total = sum((weight for _, _, weight in filled), start=Decimal(0))
    scale = Decimal(100) if total <= Decimal("1.5") else Decimal(1)
    covered_pct = total * scale
    if not MINIMUM_COVERED_PCT <= covered_pct <= MAXIMUM_COVERED_PCT:
        raise FundFileError(f"{source.scheme_name}: ISIN rows cover {covered_pct}%")
    marked = sum(1 for _, _, weight, _ in raw if weight is None)
    logger.info(
        "%s: %d securities (%d below 0.01%%), %.2f%% of net assets",
        source.scheme_name,
        len(raw),
        marked,
        covered_pct,
    )

    return [
        Holding(
            source.scheme_code,
            source.scheme_name,
            isin,
            name,
            weight * scale,
            source.file_name,
        )
        for isin, name, weight in filled
    ]


def merge_repeated_isins(holdings: list[Holding]) -> list[Holding]:
    """Add weights of an ISIN listed more than once in a fund (for example, in two lots)."""
    merged: dict[tuple[str, str], Holding] = {}
    for holding in holdings:
        key = (holding.scheme_code, holding.isin)
        existing = merged.get(key)
        if existing is None:
            merged[key] = holding
        else:
            merged[key] = Holding(
                existing.scheme_code,
                existing.scheme_name,
                existing.isin,
                existing.instrument_name,
                existing.weight_pct + holding.weight_pct,
                existing.source_file,
            )
    return list(merged.values())


def main() -> int:
    """Extract all funds and write the curated CSV."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    holdings: list[Holding] = []
    for source in FUND_SOURCES:
        holdings.extend(merge_repeated_isins(extract_holdings(source)))

    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "scheme_code",
                "scheme_name",
                "as_of",
                "isin",
                "instrument_name",
                "weight_pct",
                "source_file",
            ]
        )
        for holding in holdings:
            writer.writerow(
                [
                    holding.scheme_code,
                    holding.scheme_name,
                    AS_OF,
                    holding.isin,
                    holding.instrument_name,
                    f"{holding.weight_pct:.4f}",
                    holding.source_file,
                ]
            )
    logger.info(
        "Wrote %d holdings for %d funds to %s",
        len(holdings),
        len(FUND_SOURCES),
        OUTPUT_PATH,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
