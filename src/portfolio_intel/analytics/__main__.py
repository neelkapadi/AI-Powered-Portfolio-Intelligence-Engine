"""Command-line entry point: ``python -m portfolio_intel.analytics PORTFOLIO.csv``.

Prints valuation, returns, risk, benchmark comparison, concentration, fund
look-through, independent bets, risk contribution, the volatility forecast, tail
risk, stress tests and risk-based reallocation for each portfolio. Needs
the market data built by ``python -m portfolio_intel.market_data`` and the fund
holdings file in ``data/reference/``.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from portfolio_intel.analytics.look_through import OTHER_ASSETS, OTHER_ASSETS_NAME
from portfolio_intel.analytics.portfolio_analysis import (
    PortfolioPerformance,
    build_market_data,
)
from portfolio_intel.analytics.report import PortfolioAnalytics, analyze_portfolio
from portfolio_intel.analytics.risk import DEFAULT_RISK_FREE_RATE
from portfolio_intel.forecasting.portfolio_forecast import fit_holding_models
from portfolio_intel.forecasting.training_data import load_training_prices
from portfolio_intel.market_data.fund_holdings import isin_to_symbol, load_fund_holdings
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    latest_fund_holdings_path,
    load_nav_history,
    load_nifty_500_list,
    load_reference_corporate_actions,
    read_cached_table,
)
from portfolio_intel.optimization.suggestions import ReallocationSuggestions
from portfolio_intel.portfolio import AssetType, load_portfolio

DISCLAIMER = "Analytics for education and decision support, not investment advice."


def format_performance(name: str, performance: PortfolioPerformance) -> list[str]:
    """Report lines for valuation, returns, risk and benchmarks."""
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
    return lines


def format_hidden_risks(analytics: PortfolioAnalytics) -> list[str]:
    """Report lines for concentration, look-through, bets and risk contribution."""
    holding = analytics.holding_concentration
    stock = analytics.stock_concentration
    lines = [
        "",
        f"  Concentration      {holding.holdings_count} holdings behave like "
        f"{holding.effective_holdings:.1f} equal ones; top 5 = {holding.top_5_weight:.1%}",
        f"  After look-through {stock.holdings_count} lines behave like "
        f"{stock.effective_holdings:.1f} equal ones; top 5 = {stock.top_5_weight:.1%}",
        f"  Independent bets   {len(analytics.independent_bets)} groups of holdings "
        "that move together:",
    ]
    for group in analytics.independent_bets:
        lines.append(f"    - {', '.join(group)}")

    lines.append("  Largest true exposures (direct + through funds):")
    for exposure in analytics.look_through[:6]:
        label = (
            OTHER_ASSETS_NAME if exposure.symbol == OTHER_ASSETS else exposure.symbol
        )
        lines.append(
            f"    {label:<32} {exposure.total_weight:6.1%}  "
            f"(direct {exposure.direct_weight:5.1%}, "
            f"via funds {exposure.via_funds_weight:5.1%})"
        )

    lines.append("  Sector weights (look-through):")
    for sector, weight in list(analytics.sector_weights.items())[:5]:
        lines.append(f"    {sector:<40} {weight:6.1%}")

    lines.append("  Share of risk versus share of money:")
    ranked = sorted(
        analytics.risk_contributions.items(), key=lambda item: item[1], reverse=True
    )
    for identifier, risk_share in ranked[:5]:
        money_share = analytics.performance.weights[identifier]
        lines.append(
            f"    {identifier:<12} risk {risk_share:6.1%}  money {money_share:6.1%}"
        )

    forecast = analytics.volatility_forecast
    if forecast is not None:
        lines.append(
            f"  Next {forecast.horizon_days} trading days (HAR forecast): portfolio "
            f"volatility {forecast.portfolio_volatility:.1%} a year"
        )
        riskiest = sorted(
            forecast.holding_volatility.items(), key=lambda item: item[1], reverse=True
        )
        for identifier, volatility in riskiest[:3]:
            lines.append(f"    {identifier:<12} forecast volatility {volatility:6.1%}")

    tail = analytics.tail_risk
    if tail is not None:
        value = float(analytics.performance.market_value_inr)
        lines.append(
            f"  Next-month loss (simulated, {tail.paths:,} paths): 95% VaR "
            f"{tail.value_at_risk_95:.1%} (about Rs {tail.value_at_risk_95 * value:,.0f}), "
            f"CVaR {tail.expected_shortfall_95:.1%}; 99% VaR {tail.value_at_risk_99:.1%} "
            f"(normal model would say {tail.normal_value_at_risk_99:.1%})"
        )
        lines.append(
            f"    chance of losing more than 10% in a month: "
            f"{tail.probability_large_loss:.1%}"
        )
    doubled = analytics.tail_risk_doubled_volatility
    if doubled is not None:
        lines.append(
            f"    if volatility doubled: 95% VaR {doubled.value_at_risk_95:.1%}, "
            f"99% VaR {doubled.value_at_risk_99:.1%}"
        )

    lines.append("  Stress tests (today's holdings):")
    for result in analytics.stress_tests:
        market = (
            ""
            if result.market_return is None
            else f" (Nifty 50 {result.market_return:+.1%})"
        )
        note = (
            f"; {len(result.proxied_holdings)} estimated from beta"
            if result.proxied_holdings
            else ""
        )
        lines.append(
            f"    {result.scenario:<36} {result.portfolio_return:+7.1%}{market}{note}"
        )

    if analytics.fund_overlaps:
        lines.append("  Fund overlap (share of assets held in common):")
        for pair in analytics.fund_overlaps[:3]:
            lines.append(
                f"    {pair.first_fund} and {pair.second_fund}: {pair.overlap:.1%}"
            )
    return lines


def format_reallocation(
    suggestions: ReallocationSuggestions, market_value_inr: float
) -> list[str]:
    """Report lines comparing current weights with each risk-based reallocation."""
    cap_note = ""
    if suggestions.sector_cap > suggestions.preferred_sector_cap:
        cap_note = (
            f" (raised from {suggestions.preferred_sector_cap:.0%}: the current "
            "holdings cannot spread further)"
        )
    lines = [
        "",
        "  Risk-based reallocation of the same holdings (no new securities):",
        f"    limits: {suggestions.holding_cap:.0%} per holding, "
        f"{suggestions.sector_cap:.0%} per sector{cap_note}",
        f"    {'Method':<26} {'vol':>6} {'95% VaR':>8} {'top sector':>10} "
        f"{'eff. holdings':>13} {'largest bet':>11} {'turnover':>8}",
    ]
    for allocation in suggestions.allocations:
        value_at_risk = (
            "n/a"
            if allocation.value_at_risk_95 is None
            else f"{allocation.value_at_risk_95:.1%}"
        )
        breaches = (
            f"  breaks: {'; '.join(allocation.limit_breaches)}"
            if allocation.limit_breaches
            else ""
        )
        lines.append(
            f"    {allocation.method:<26} {allocation.forecast_volatility:>6.1%} "
            f"{value_at_risk:>8} {allocation.largest_sector_weight:>10.1%} "
            f"{allocation.effective_holdings:>13.1f} "
            f"{allocation.largest_bet_weight:>11.1%} {allocation.turnover:>8.0%}"
            f"{breaches}"
        )

    # The three largest moves per method, in approximate rupees at today's value.
    current = suggestions.allocations[0].weights
    lines.append("    Largest changes (approximate, at today's value):")
    for allocation in suggestions.allocations[1:]:
        changes = sorted(
            current,
            key=lambda identifier: abs(
                allocation.weights[identifier] - current[identifier]
            ),
            reverse=True,
        )[:3]
        moves = ", ".join(
            f"{identifier} {allocation.weights[identifier] - current[identifier]:+.1%} "
            f"(Rs {(allocation.weights[identifier] - current[identifier]) * market_value_inr:+,.0f})"
            for identifier in changes
        )
        lines.append(f"      {allocation.method}: {moves}")
    return lines


def format_report(name: str, analytics: PortfolioAnalytics) -> str:
    """Plain-text summary of one portfolio's analytics."""
    lines = format_performance(name, analytics.performance)
    lines.extend(format_hidden_risks(analytics))
    if analytics.reallocation is not None:
        lines.extend(
            format_reallocation(
                analytics.reallocation,
                float(analytics.performance.market_value_inr),
            )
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
    parser.add_argument(
        "--training-portfolios",
        type=Path,
        default=Path("sample_portfolios"),
        help="portfolios whose stocks train the volatility model",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Analyse each portfolio file and print its report."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    paths = DataPaths(arguments.data_dir)
    price_table = read_cached_table(paths.equity_prices_path)
    index_table = read_cached_table(paths.index_closes_path)
    corporate_actions = load_reference_corporate_actions(paths)
    fund_holdings = load_fund_holdings(latest_fund_holdings_path(paths))
    isin_symbols = isin_to_symbol(price_table)
    nifty_500 = load_nifty_500_list(paths)
    industries = dict(zip(nifty_500["symbol"], nifty_500["industry"], strict=True))
    stock_prices, fund_prices = load_training_prices(
        paths,
        price_table=price_table,
        corporate_actions=corporate_actions,
        portfolio_dir=arguments.training_portfolios,
    )
    volatility_models = fit_holding_models(stock_prices, fund_prices)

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
        analytics = analyze_portfolio(
            lots,
            market_data,
            fund_holdings=fund_holdings,
            isin_symbols=isin_symbols,
            industries=industries,
            as_of=arguments.as_of,
            risk_free_rate=arguments.risk_free_rate,
            volatility_models=volatility_models,
        )
        print(format_report(portfolio_path.stem, analytics))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
