"""Command-line entry point: ``python -m portfolio_intel.chat PORTFOLIO.csv``.

Opens a chat about one portfolio. Needs ``GROQ_API_KEY`` (free at
console.groq.com). ``--question`` asks one or more questions and exits;
without it, questions are read from the keyboard until "quit".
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
    load_analysis_inputs,
    load_portfolio_market_data,
)
from portfolio_intel.analytics.report import analyze_portfolio
from portfolio_intel.chat.agent import PortfolioAgent
from portfolio_intel.chat.session import PortfolioSession, build_session
from portfolio_intel.insights.assessment import assess_portfolio
from portfolio_intel.insights.language_model import groq_client_from_environment
from portfolio_intel.market_data.fund_holdings import fund_names

QUIT_WORDS = frozenset({"quit", "exit", "q"})


def open_portfolio(arguments: argparse.Namespace) -> PortfolioSession:
    """Analyse the portfolio file and prepare it for chat."""
    inputs = load_analysis_inputs(
        arguments.data_dir, training_portfolios=arguments.training_portfolios
    )
    names = fund_names(inputs.fund_holdings)
    lots, market_data = load_portfolio_market_data(
        arguments.portfolio, inputs, as_of=arguments.as_of
    )
    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=inputs.fund_holdings,
        isin_symbols=inputs.isin_symbols,
        industries=inputs.industries,
        as_of=arguments.as_of,
        volatility_models=inputs.volatility_models,
    )
    # The chat answers from facts, so the summary template is enough here.
    health = assess_portfolio(
        arguments.portfolio.stem, analytics, fund_names=names, model=None
    )
    return build_session(
        arguments.portfolio.stem,
        market_data,
        analytics,
        health,
        fund_holdings=inputs.fund_holdings,
        isin_symbols=inputs.isin_symbols,
        industries=inputs.industries,
        fund_names=names,
    )


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.chat")
    parser.add_argument("portfolio", type=Path, help="portfolio CSV file")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--training-portfolios",
        type=Path,
        default=Path("sample_portfolios"),
        help="portfolios whose stocks train the volatility model",
    )
    parser.add_argument(
        "--question", action="append", help="ask this and exit (repeatable)"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run a chat session about one portfolio."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    arguments = parse_arguments(argv)

    with requests.Session() as http:
        model = groq_client_from_environment(os.environ, http)
        if model is None:
            print(
                "Set GROQ_API_KEY to chat (a free key is available at console.groq.com)."
            )
            return 2

        print(f"Analysing {arguments.portfolio.stem}...")
        session = open_portfolio(arguments)
        score = session.health.score
        print(
            f"{session.name}: health score {score.total:.0f}/100 ({score.band}). "
            "Ask about holdings, risk, sectors or what-ifs; 'quit' to stop.\n"
        )
        agent = PortfolioAgent(session, model)

        questions = arguments.question
        if questions:
            for question in questions:
                print(f"You: {question}\n\n{agent.ask(question).text}\n")
            return 0

        while True:
            try:
                question = input("You: ").strip()
            except EOFError:
                return 0
            if question.casefold() in QUIT_WORDS:
                return 0
            if question:
                print(f"\n{agent.ask(question).text}\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
