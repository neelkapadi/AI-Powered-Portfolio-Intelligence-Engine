"""Command-line entry point: ``python -m portfolio_intel.api``.

Loads the market data, fits the volatility models and serves the API at
http://127.0.0.1:8000 (interactive documentation at /docs). Chat and
model-written summaries need ``GROQ_API_KEY``; everything else works without.
"""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import requests
import uvicorn

from portfolio_intel.analytics.portfolio_files import load_analysis_inputs
from portfolio_intel.api.app import create_app
from portfolio_intel.api.service import PortfolioService, nav_source_with_download
from portfolio_intel.insights.language_model import groq_client_from_environment
from portfolio_intel.market_data.fund_holdings import fund_names


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """Define and parse the command-line interface."""
    parser = argparse.ArgumentParser(prog="python -m portfolio_intel.api")
    # Local only by default; serving beyond this machine needs authentication first.
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--portfolios", type=Path, default=Path("sample_portfolios"))
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Prepare the service and serve it until stopped."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    arguments = parse_arguments(argv)

    logging.info("Loading market data and fitting volatility models...")
    inputs = load_analysis_inputs(
        arguments.data_dir, training_portfolios=arguments.portfolios
    )
    with requests.Session() as http:
        model = groq_client_from_environment(os.environ, http)
        service = PortfolioService(
            inputs,
            nav_source=nav_source_with_download(inputs.paths, http),
            fund_names=fund_names(inputs.fund_holdings),
            as_of=max(inputs.index_table["trade_date"]),
            summary_model=model,
            chat_model=model,
        )
        app = create_app(service, sample_dir=arguments.portfolios)
        uvicorn.run(app, host=arguments.host, port=arguments.port)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
