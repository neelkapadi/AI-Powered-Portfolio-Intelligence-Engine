"""Download raw files, build cached tables and load them back.

Layout under the data directory:
    raw/        original files exactly as published (never edited)
    cache/      Parquet tables rebuilt from raw/ by ``build_tables``
    reference/  hand-downloaded files that code cannot fetch (committed)
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from portfolio_intel.market_data.bhavcopy import (
    bhavcopy_raw_path,
    bhavcopy_url,
    parse_bhavcopy,
)
from portfolio_intel.market_data.corporate_actions import (
    CorporateAction,
    load_corporate_actions,
)
from portfolio_intel.market_data.http_fetch import (
    HttpClient,
    fetch_bytes,
    save_download,
)
from portfolio_intel.market_data.indices import (
    index_close_raw_path,
    index_close_trade_date,
    index_close_url,
    parse_index_closes,
)
from portfolio_intel.market_data.nav import (
    NavFormatError,
    NavHistory,
    nav_history_url,
    parse_nav_history,
)
from portfolio_intel.market_data.nse_archive import download_daily_files
from portfolio_intel.market_data.price_history import (
    MissingPriceDataError,
    adjust_for_corporate_actions,
    find_unexplained_jumps,
    to_close_rupees,
)
from portfolio_intel.market_data.sectors import NIFTY_500_LIST_URL, parse_nifty_500_list
from portfolio_intel.portfolio import AssetType, Lot

logger = logging.getLogger(__name__)


class MissingSourceFileError(FileNotFoundError):
    """A required raw or reference file has not been downloaded yet."""


@dataclass(frozen=True)
class DataPaths:
    """Locations of raw, cached and reference data under one directory."""

    root: Path

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def reference_dir(self) -> Path:
        return self.root / "reference"

    @property
    def equity_prices_path(self) -> Path:
        return self.cache_dir / "equity_prices.parquet"

    @property
    def index_closes_path(self) -> Path:
        return self.cache_dir / "index_closes.parquet"

    @property
    def nifty_500_list_path(self) -> Path:
        return self.raw_dir / "reference" / "ind_nifty500list.csv"

    @property
    def corporate_actions_paths(self) -> list[Path]:
        return sorted(self.reference_dir.glob("nse_corporate_actions*.csv"))

    def nav_path(self, scheme_code: str) -> Path:
        return self.raw_dir / "nav" / f"{scheme_code}.json"


def download_daily_archives(
    client: HttpClient,
    paths: DataPaths,
    *,
    start: date,
    end: date,
    today: date,
    pause_seconds: float,
) -> None:
    """Download equity bhavcopies and index closing files for a date range."""
    bhavcopy_days = download_daily_files(
        client,
        start=start,
        end=end,
        today=today,
        url_for_date=bhavcopy_url,
        raw_path_for_date=lambda day: bhavcopy_raw_path(paths.raw_dir, day),
        pause_seconds=pause_seconds,
    )
    index_days = download_daily_files(
        client,
        start=start,
        end=end,
        today=today,
        url_for_date=index_close_url,
        raw_path_for_date=lambda day: index_close_raw_path(paths.raw_dir, day),
        pause_seconds=pause_seconds,
    )
    logger.info(
        "Trading days available: %d bhavcopies, %d index files",
        bhavcopy_days,
        index_days,
    )


def download_single_file(client: HttpClient, url: str, target_path: Path) -> None:
    """Download one file unless it is already cached.

    Raises:
        MissingSourceFileError: The source reports that the file does not exist.
    """
    if target_path.exists():
        return
    body = fetch_bytes(client, url)
    if body is None:
        raise MissingSourceFileError(f"Source has no file at {url}")
    save_download(target_path, body)


def download_reference_and_navs(
    client: HttpClient, paths: DataPaths, *, scheme_codes: Iterable[str]
) -> None:
    """Download the Nifty 500 industry list and the NAV history of each scheme."""
    download_single_file(client, NIFTY_500_LIST_URL, paths.nifty_500_list_path)
    for scheme_code in sorted(set(scheme_codes)):
        download_single_file(
            client, nav_history_url(scheme_code), paths.nav_path(scheme_code)
        )


def build_tables(paths: DataPaths) -> None:
    """Parse every raw daily file into the cached Parquet tables.

    Raises:
        MissingSourceFileError: No raw daily files have been downloaded.
    """
    bhavcopy_files = sorted((paths.raw_dir / "bhavcopy").glob("*/*.zip"))
    index_files = sorted((paths.raw_dir / "indices").glob("*/*.csv"))
    if not bhavcopy_files or not index_files:
        raise MissingSourceFileError("Run the download command before building")

    prices = pd.concat(
        [parse_bhavcopy(path.read_bytes()) for path in bhavcopy_files],
        ignore_index=True,
    )
    index_closes = pd.concat(
        [
            parse_index_closes(
                path.read_bytes(), trade_date=index_close_trade_date(path)
            )
            for path in index_files
        ],
        ignore_index=True,
    )

    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(paths.equity_prices_path, index=False)
    index_closes.to_parquet(paths.index_closes_path, index=False)
    logger.info(
        "Built %d price rows from %d days and %d index rows from %d days",
        len(prices),
        len(bhavcopy_files),
        len(index_closes),
        len(index_files),
    )


def read_cached_table(table_path: Path) -> pd.DataFrame:
    """Read a cached table, with trade dates as ``datetime.date`` values.

    Raises:
        MissingSourceFileError: The table has not been built yet.
    """
    if not table_path.exists():
        raise MissingSourceFileError(f"{table_path.name} not built; run build first")
    table = pd.read_parquet(table_path)
    table["trade_date"] = pd.to_datetime(table["trade_date"]).dt.date
    return table


def load_nifty_500_list(paths: DataPaths) -> pd.DataFrame:
    """Read the downloaded Nifty 500 industry list."""
    if not paths.nifty_500_list_path.exists():
        raise MissingSourceFileError("Nifty 500 list not downloaded")
    return parse_nifty_500_list(paths.nifty_500_list_path.read_bytes())


def load_reference_corporate_actions(paths: DataPaths) -> list[CorporateAction]:
    """Read every NSE corporate actions export saved under ``reference/``.

    Raises:
        MissingSourceFileError: No export has been saved yet.
    """
    csv_paths = paths.corporate_actions_paths
    if not csv_paths:
        raise MissingSourceFileError(
            f"No nse_corporate_actions*.csv files in {paths.reference_dir}"
        )
    return load_corporate_actions(csv_paths)


def latest_fund_holdings_path(paths: DataPaths) -> Path:
    """The most recent ``fund_holdings_<YYYY-MM>.csv`` under ``reference/``.

    Raises:
        MissingSourceFileError: No fund holdings file has been built.
    """
    candidates = sorted(paths.reference_dir.glob("fund_holdings_*.csv"))
    if not candidates:
        raise MissingSourceFileError(
            f"No fund_holdings_*.csv in {paths.reference_dir}; "
            "run scripts/build_fund_holdings.py"
        )
    return candidates[-1]


def load_nav_history(paths: DataPaths, scheme_code: str) -> NavHistory:
    """Read the downloaded NAV history of one scheme."""
    nav_path = paths.nav_path(scheme_code)
    if not nav_path.exists():
        raise MissingSourceFileError(f"NAV history for {scheme_code} not downloaded")
    return parse_nav_history(nav_path.read_bytes(), scheme_code=scheme_code)


def find_stock_data_problems(
    lots: Sequence[Lot],
    *,
    price_table: pd.DataFrame,
    actions: Sequence[CorporateAction],
) -> list[str]:
    """Stocks without prices, or with jumps no split or bonus explains."""
    problems: list[str] = []
    symbols = sorted(
        {lot.identifier for lot in lots if lot.asset_type is AssetType.EQUITY}
    )
    if symbols:
        try:
            closes = to_close_rupees(price_table, symbols)
        except MissingPriceDataError as exc:
            problems.append(str(exc))
        else:
            adjusted = adjust_for_corporate_actions(closes, actions)
            for jump in find_unexplained_jumps(adjusted):
                problems.append(
                    f"{jump.symbol}: unexplained {jump.change:+.0%} move on "
                    f"{jump.trade_date}"
                )
    return problems


def find_portfolio_data_problems(
    lots: Sequence[Lot],
    paths: DataPaths,
    *,
    price_table: pd.DataFrame,
    actions: Sequence[CorporateAction],
) -> list[str]:
    """Describe every reason a portfolio cannot be analysed; empty means ready.

    Checks that each stock has prices with no unexplained jumps after split and
    bonus adjustment, and that each fund has a NAV history.
    """
    problems = find_stock_data_problems(lots, price_table=price_table, actions=actions)

    scheme_codes = sorted(
        {lot.identifier for lot in lots if lot.asset_type is AssetType.MUTUAL_FUND}
    )
    for scheme_code in scheme_codes:
        try:
            load_nav_history(paths, scheme_code)
        except (MissingSourceFileError, NavFormatError) as exc:
            problems.append(str(exc))

    return problems
