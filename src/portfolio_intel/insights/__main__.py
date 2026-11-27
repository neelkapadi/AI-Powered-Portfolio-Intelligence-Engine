"""Command-line entry point: ``python -m portfolio_intel.insights PORTFOLIO.csv``.

Prints each portfolio's health score, its insights and a plain-English
summary. The summary is written by Groq's free-tier model when the
``GROQ_API_KEY`` environment variable is set, and by a fixed template
otherwise (or with ``--no-model``).
"""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import requests

from portfolio_intel.analytics.portfolio_files import (
    analyze_portfolio_file,
    load_analysis_inputs,
)
from portfolio_intel.insights.assessment import HealthReport, assess_portfolio
from portfolio_intel.insights.language_model import groq_client_from_environment
from portfolio_intel.market_data.fund_holdings import fund_names


def format_health_report(name: str, report: HealthReport) -> str:
    """Plain-text score breakdown, insights and summary for one portfolio."""
    score = report.score
    lines = [f"{name}: health score {score.total:.0f}/100 ({score.band})", ""]
    for component in score.components:
        lines.append(
            f"  {component.component:<20} {component.score:5.0f}  "
            f"(weight {component.weight:.0%})"
        )
        for criterion in component.criteria:
            lines.append(
                f"      {criterion.name:<38} {criterion.value:8.3f}  "
                f"-> {criterion.score:3.0f}  (good {criterion.good}, poor {criterion.poor})"
            )

    lines.extend(["", "  Insights:"])
    for insight in report.insights:
        lines.append(f"    [{insight.severity.name}] {insight.title}.")
        lines.append(f"        {insight.detail} {insight.action}")

    lines.extend(["", f"  Summary ({report.summary.source}):"])
    lines.extend(f"    {line}" for line in report.summary.text.splitlines())
    return "\n".join(lines)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.insights")
    parser.add_argument("portfolios", type=Path, nargs="+", help="portfolio CSV files")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--training-portfolios",
        type=Path,
        default=Path("sample_portfolios"),
        help="portfolios whose stocks train the volatility model",
    )
    parser.add_argument(
        "--no-model", action="store_true", help="use the template summary only"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Assess each portfolio file and print its health report."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)
    inputs = load_analysis_inputs(
        arguments.data_dir, training_portfolios=arguments.training_portfolios
    )
    names = fund_names(inputs.fund_holdings)

    with requests.Session() as session:
        model = (
            None
            if arguments.no_model
            else groq_client_from_environment(os.environ, session)
        )
        if model is None and not arguments.no_model:
            print("GROQ_API_KEY is not set: summaries use the template.\n")
        for portfolio_path in arguments.portfolios:
            analytics = analyze_portfolio_file(
                portfolio_path, inputs, as_of=arguments.as_of
            )
            report = assess_portfolio(
                portfolio_path.stem, analytics, fund_names=names, model=model
            )
            print(format_health_report(portfolio_path.stem, report))
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
