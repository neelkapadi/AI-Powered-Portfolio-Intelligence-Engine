"""Command-line entry point: ``python -m portfolio_intel.analytics PORTFOLIO.csv``.

Prints valuation, returns, risk and benchmark comparison for one portfolio.
Needs the market data built by ``python -m portfolio_intel.market_data``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from portfolio_intel.analytics.portfolio_analysis import (
    PortfolioPerformance,
    analyze_performance,
    build_market_data,
)
from portfolio_intel.analytics.risk import DEFAULT_RISK_FREE_RATE
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    load_nav_history,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.portfolio import AssetType, load_portfolio

DISCLAIMER = "Analytics for education and decision support, not investment advice."


def format_report(name: str, performance: PortfolioPerformance) -> str:
    """Plain-text summary of one portfolio's analytics."""
    risk = performance.risk
    if risk.max_drawdown_peak is None:
        drawdown_detail = "never below a previous peak"
    else:
        recovery = (
            f"recovered {risk.max_drawdown_recovery}"
            if risk.max_drawdown_recovery
            else "not yet recovered"
        )
        drawdown_detail = (
            f"{risk.max_drawdown_peak} to {risk.max_drawdown_trough}, {recovery}"
        )
    sortino_text = "n/a" if risk.sortino_ratio is None else f"{risk.sortino_ratio:.2f}"
    lines = [
        f"Portfolio: {name} (as of {performance.as_of})",
        "",
        f"  Market value       Rs {performance.market_value_inr:,.2f}",
        f"  Amount invested    Rs {performance.cost_basis_inr:,.2f}",
        f"  Unrealised gain    Rs {performance.unrealized_gain_inr:,.2f}",
        f"  XIRR               {performance.xirr:.2%} a year (your money's return)",
        f"  Time-weighted CAGR {performance.time_weighted_cagr:.2%} a year "
        f"(holdings' return since {performance.first_purchase})",
        "",
        f"  Volatility         {risk.annualized_volatility:.2%} a year",
        f"  Max drawdown       {risk.max_drawdown:.2%} ({drawdown_detail})",
        f"  1-day VaR (95%)    {risk.value_at_risk_95:.2%}; "
        f"average loss beyond it (CVaR) {risk.expected_shortfall_95:.2%}",
        f"  Sharpe / Sortino   {risk.sharpe_ratio:.2f} / {sortino_text} "
        f"(risk-free rate {risk.risk_free_rate:.1%})",
        "",
    ]
    for comparison in performance.benchmarks:
        marker = (
            " (primary)"
            if comparison.benchmark_name == performance.primary_benchmark
            else ""
        )
        lines.append(
            f"  vs {comparison.benchmark_name}{marker}: beta {comparison.beta:.2f}, "
            f"alpha {comparison.alpha:+.2%}, R-squared {comparison.r_squared:.2f}, "
            f"tracking error {comparison.tracking_error:.2%}, "
            f"up/down capture {comparison.up_capture:.2f}/{comparison.down_capture:.2f}"
        )
    lines.append("")
    lines.append("  Largest holdings:")
    for holding in performance.holdings[:5]:
        weight = performance.weights[holding.identifier]
        lines.append(
            f"    {holding.identifier:<12} {weight:6.1%}  Rs {holding.market_value_inr:>14,.2f}"
            f"  (price {holding.price.price_inr} on {holding.price.trade_date})"
        )
    lines.extend(["", DISCLAIMER])
    return "\n".join(lines)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.analytics")
    parser.add_argument("portfolios", type=Path, nargs="+", help="portfolio CSV files")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--risk-free-rate", type=float, default=DEFAULT_RISK_FREE_RATE)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Analyse each portfolio file and print its report."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)
    price_table = read_cached_table(paths.equity_prices_path)
    index_table = read_cached_table(paths.index_closes_path)
    corporate_actions = load_reference_corporate_actions(paths)

    for portfolio_path in arguments.portfolios:
        lots = load_portfolio(portfolio_path, as_of=arguments.as_of)
        nav_histories = {
            lot.identifier: load_nav_history(paths, lot.identifier)
            for lot in lots
            if lot.asset_type is AssetType.MUTUAL_FUND
        }
        market_data = build_market_data(
            lots,
            price_table=price_table,
            index_table=index_table,
            corporate_actions=corporate_actions,
            nav_histories=nav_histories,
            as_of=arguments.as_of,
        )
        performance = analyze_performance(
            lots,
            market_data,
            as_of=arguments.as_of,
            risk_free_rate=arguments.risk_free_rate,
        )
        print(format_report(portfolio_path.stem, performance))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
