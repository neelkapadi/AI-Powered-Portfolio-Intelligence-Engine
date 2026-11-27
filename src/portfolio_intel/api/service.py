"""Analysed portfolios kept in memory, behind the HTTP endpoints.

Market data and volatility models are loaded once when the service starts;
each uploaded portfolio is analysed once and kept, so later requests answer
instantly. At most ``max_portfolios`` are kept; the oldest is dropped first.

Uploads are untrusted: the CSV is validated row by row, every stock must have
clean prices, every fund a NAV history (fetched on demand from the official
source when not yet downloaded), and anything that prevents analysis is
reported as a list of problems instead of an error deep inside the analytics.
"""

import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from portfolio_intel.analytics.performance import MissingHistoryError
from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.analytics.portfolio_files import AnalysisInputs
from portfolio_intel.analytics.report import analyze_portfolio
from portfolio_intel.analytics.valuation import MissingPriceError
from portfolio_intel.chat.agent import AgentAnswer, PortfolioAgent
from portfolio_intel.chat.session import PortfolioSession, build_session
from portfolio_intel.forecasting.portfolio_forecast import InsufficientHistoryError
from portfolio_intel.insights.assessment import assess_portfolio
from portfolio_intel.insights.language_model import ChatModel, LanguageModel
from portfolio_intel.market_data.http_fetch import (
    HttpClient,
    SourceAccessDeniedError,
    SourceUnavailableError,
)
from portfolio_intel.market_data.indices import MissingIndexError
from portfolio_intel.market_data.nav import NavFormatError, NavHistory, nav_history_url
from portfolio_intel.market_data.pipeline import (
    DataPaths,
    MissingSourceFileError,
    download_single_file,
    find_stock_data_problems,
    load_nav_history,
)
from portfolio_intel.market_data.price_history import MissingPriceDataError
from portfolio_intel.portfolio import AssetType, Lot, parse_portfolio

logger = logging.getLogger(__name__)

DEFAULT_MAX_PORTFOLIOS = 50
NavSource = Callable[[str], NavHistory]


class PortfolioNotFoundError(LookupError):
    """No portfolio with this id is loaded."""


class PortfolioDataError(ValueError):
    """The portfolio is valid but the data needed to analyse it is missing."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("The portfolio cannot be analysed with the available data")
        self.problems = problems


class ChatUnavailableError(RuntimeError):
    """No language model is configured (GROQ_API_KEY is not set)."""


@dataclass
class StoredPortfolio:
    """One analysed portfolio and its chat conversation."""

    portfolio_id: str
    session: PortfolioSession
    agent: PortfolioAgent | None


def nav_source_with_download(paths: DataPaths, client: HttpClient) -> NavSource:
    """NAV histories from disk, downloading from mfapi.in when not yet cached."""

    def load(scheme_code: str) -> NavHistory:
        if not paths.nav_path(scheme_code).exists():
            logger.info("Downloading NAV history for scheme %s", scheme_code)
            download_single_file(
                client, nav_history_url(scheme_code), paths.nav_path(scheme_code)
            )
        return load_nav_history(paths, scheme_code)

    return load


class PortfolioService:
    """Analyses uploaded portfolios and answers questions about them."""

    def __init__(
        self,
        inputs: AnalysisInputs,
        *,
        nav_source: NavSource,
        fund_names: Mapping[str, str],
        as_of: date,
        summary_model: LanguageModel | None,
        chat_model: ChatModel | None,
        max_portfolios: int = DEFAULT_MAX_PORTFOLIOS,
    ) -> None:
        self.inputs = inputs
        self.nav_source = nav_source
        self.fund_names = dict(fund_names)
        self.as_of = as_of
        self.summary_model = summary_model
        self.chat_model = chat_model
        self.max_portfolios = max_portfolios
        self.portfolios: OrderedDict[str, StoredPortfolio] = OrderedDict()
        self.lock = threading.Lock()

    def add(self, name: str, csv_text: str) -> StoredPortfolio:
        """Validate, analyse and keep a portfolio; returns it with a new id.

        Raises:
            PortfolioValidationError: The CSV is malformed or has invalid rows.
            PortfolioDataError: Prices, NAVs or history needed are missing.
        """
        lots = parse_portfolio(
            csv_text.splitlines(), source_name=name, as_of=self.as_of
        )
        session = self.analyse(name, lots)
        stored = StoredPortfolio(
            portfolio_id=uuid.uuid4().hex,
            session=session,
            agent=PortfolioAgent(session, self.chat_model) if self.chat_model else None,
        )
        with self.lock:
            self.portfolios[stored.portfolio_id] = stored
            while len(self.portfolios) > self.max_portfolios:
                self.portfolios.popitem(last=False)
        return stored

    def analyse(self, name: str, lots: list[Lot]) -> PortfolioSession:
        """Run every part of the analytics on validated lots."""
        inputs = self.inputs
        problems = find_stock_data_problems(
            lots, price_table=inputs.price_table, actions=inputs.corporate_actions
        )

        # Every fund needs its NAV history; its scheme name labels it in reports.
        names = dict(self.fund_names)
        navs: dict[str, NavHistory] = {}
        fund_codes = {
            lot.identifier for lot in lots if lot.asset_type is AssetType.MUTUAL_FUND
        }
        for code in sorted(fund_codes):
            try:
                navs[code] = self.nav_source(code)
            except (
                MissingSourceFileError,
                NavFormatError,
                SourceUnavailableError,
                SourceAccessDeniedError,
            ) as exc:
                problems.append(f"Fund {code}: {exc}")
            else:
                names.setdefault(code, navs[code].scheme_name)
        if problems:
            raise PortfolioDataError(problems)

        try:
            market_data = build_market_data(
                lots,
                price_table=inputs.price_table,
                index_table=inputs.index_table,
                corporate_actions=inputs.corporate_actions,
                nav_histories=navs,
                as_of=self.as_of,
            )
            analytics = analyze_portfolio(
                lots,
                market_data,
                fund_holdings=inputs.fund_holdings,
                isin_symbols=inputs.isin_symbols,
                industries=inputs.industries,
                as_of=self.as_of,
                volatility_models=inputs.volatility_models,
            )
        except (
            MissingPriceDataError,
            MissingPriceError,
            MissingHistoryError,
            MissingIndexError,
            InsufficientHistoryError,
        ) as exc:
            raise PortfolioDataError([str(exc)]) from exc

        health = assess_portfolio(
            name, analytics, fund_names=names, model=self.summary_model
        )
        return build_session(
            name,
            market_data,
            analytics,
            health,
            fund_holdings=inputs.fund_holdings,
            isin_symbols=inputs.isin_symbols,
            industries=inputs.industries,
            fund_names=names,
        )

    def get(self, portfolio_id: str) -> StoredPortfolio:
        """A loaded portfolio.

        Raises:
            PortfolioNotFoundError: No portfolio has this id.
        """
        with self.lock:
            stored = self.portfolios.get(portfolio_id)
        if stored is None:
            raise PortfolioNotFoundError(portfolio_id)
        return stored

    def remove(self, portfolio_id: str) -> None:
        """Forget a portfolio.

        Raises:
            PortfolioNotFoundError: No portfolio has this id.
        """
        with self.lock:
            if self.portfolios.pop(portfolio_id, None) is None:
                raise PortfolioNotFoundError(portfolio_id)

    def ask(self, portfolio_id: str, question: str) -> AgentAnswer:
        """Ask the portfolio's chat agent one question.

        Raises:
            PortfolioNotFoundError: No portfolio has this id.
            ChatUnavailableError: No language model is configured.
        """
        stored = self.get(portfolio_id)
        if stored.agent is None:
            raise ChatUnavailableError("Chat needs GROQ_API_KEY to be set")
        return stored.agent.ask(question)


def sample_portfolio_paths(sample_dir: Path) -> dict[str, Path]:
    """Sample portfolio files by name; names come from the folder, never the user."""
    return {path.stem: path for path in sorted(sample_dir.glob("*.csv"))}
