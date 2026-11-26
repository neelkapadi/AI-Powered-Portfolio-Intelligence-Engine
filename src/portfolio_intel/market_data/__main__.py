"""Command-line entry point: ``python -m portfolio_intel.market_data <command>``.

Commands:
    download  fetch NSE daily files, the Nifty 500 list and fund NAVs
    build     parse raw files into cached Parquet tables
    check     confirm every sample portfolio has clean, adjusted data
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import requests

from portfolio_intel import __version__
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    MissingSourceFileError,
    build_tables,
    download_daily_archives,
    download_reference_and_navs,
    find_portfolio_data_problems,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, Lot, load_portfolio

logger = logging.getLogger(__name__)

DEFAULT_START = date(2019, 1, 1)
# Identify the client honestly; these are public archive files.
USER_AGENT = f"portfolio-intel/{__version__} (research proof of concept)"


def load_sample_portfolios(portfolio_dir: Path, *, as_of: date) -> dict[str, list[Lot]]:
    """Load every portfolio CSV in a directory, keyed by file stem."""
    portfolio_paths = sorted(portfolio_dir.glob("*.csv"))
    if not portfolio_paths:
        raise MissingSourceFileError(f"No portfolio CSV files in {portfolio_dir}")
    return {path.stem: load_portfolio(path, as_of=as_of) for path in portfolio_paths}


def run_download(arguments: argparse.Namespace, paths: DataPaths) -> None:
    """Fetch every raw file the sample portfolios need."""
    today = date.today()
    portfolios = load_sample_portfolios(arguments.portfolios, as_of=today)
    scheme_codes = [
        lot.identifier
        for lots in portfolios.values()
        for lot in lots
        if lot.asset_type is AssetType.MUTUAL_FUND
    ]

    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        download_reference_and_navs(session, paths, scheme_codes=scheme_codes)
        download_daily_archives(
            session,
            paths,
            start=arguments.start,
            end=arguments.end,
            today=today,
            pause_seconds=arguments.pause_seconds,
        )


def run_check(arguments: argparse.Namespace, paths: DataPaths) -> bool:
    """Report data problems for each sample portfolio; True when all are clean."""
    price_table = read_cached_table(paths.equity_prices_path)
    actions = load_reference_corporate_actions(paths)
    portfolios = load_sample_portfolios(arguments.portfolios, as_of=date.today())

    is_clean = True
    for name, lots in portfolios.items():
        problems = find_portfolio_data_problems(
            lots, paths, price_table=price_table, actions=actions
        )
        if problems:
            is_clean = False
            logger.error("%s: %d problem(s)", name, len(problems))
            for problem in problems:
                logger.error("  %s", problem)
        else:
            logger.info("%s: %d lots ready", name, len(lots))
    return is_clean


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.market_data")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="fetch raw files")
    download.add_argument("--start", type=date.fromisoformat, default=DEFAULT_START)
    download.add_argument(
        "--end", type=date.fromisoformat, default=date.today() - timedelta(days=1)
    )
    download.add_argument("--pause-seconds", type=float, default=1.0)
    download.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))

    commands.add_parser("build", help="parse raw files into cached tables")

    check = commands.add_parser("check", help="validate sample portfolio data")
    check.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))

    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run one command and return a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)

    if arguments.command == "download":
        run_download(arguments, paths)
        return 0
    if arguments.command == "build":
        build_tables(paths)
        return 0
    return 0 if run_check(arguments, paths) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
