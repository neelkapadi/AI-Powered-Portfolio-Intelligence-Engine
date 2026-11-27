from fractions import Fraction

import pandas as pd
import pytest

from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.analytics.report import PortfolioAnalytics, analyze_portfolio
from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    return_panel,
)
from portfolio_intel.insights.assessment import assess_portfolio
from portfolio_intel.insights.narrative import SummarySource
from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from tests.analytics.test_portfolio_analysis import (
    AS_OF,
    BONUS_DAY,
    make_lots,
    make_tables,
)

ABC_ISIN = "INE000A01011"


def make_analytics() -> PortfolioAnalytics:
    """Stock ABC and a fund holding 60% ABC, with a HAR forecast."""
    price_table, index_table, fund = make_tables()
    lots = make_lots()
    market_data = build_market_data(
        lots,
        price_table=price_table,
        index_table=index_table,
        corporate_actions=[
            CorporateAction("ABC", BONUS_DAY, ActionKind.BONUS, Fraction(1, 2))
        ],
        nav_histories={"120716": fund},
        as_of=AS_OF,
    )
    har = HarModel()
    har.fit(return_panel(market_data.prices))
    return analyze_portfolio(
        lots,
        market_data,
        fund_holdings=pd.DataFrame(
            {"scheme_code": ["120716"], "isin": [ABC_ISIN], "weight": [0.60]}
        ),
        isin_symbols={ABC_ISIN: "ABC"},
        industries={"ABC": "Information Technology"},
        as_of=AS_OF,
        volatility_models=HoldingVolatilityModels(stocks=har, funds=har),
    )


class EchoModel:
    """Answers with the first two lines of the facts, so every number is grounded."""

    def complete(self, *, system: str, user: str) -> str:
        return " ".join(user.splitlines()[:2])


def test_two_holding_portfolio_is_flagged_as_concentrated() -> None:
    report = assess_portfolio(
        "demo",
        make_analytics(),
        fund_names={"120716": "UTI Nifty 50"},
        model=EchoModel(),
    )

    assert 0 <= report.score.total <= 100
    titles = [insight.title for insight in report.insights]
    assert any(t.startswith("Information Technology is") for t in titles)
    assert any(t.startswith("ABC is") for t in titles)
    severities = [insight.severity for insight in report.insights]
    assert severities == sorted(severities, reverse=True)
    assert report.summary.source is SummarySource.LANGUAGE_MODEL
    assert f"Health score: {report.score.total:.0f} out of 100" in report.summary.text


def test_without_a_model_the_summary_uses_the_template() -> None:
    analytics = make_analytics()

    report = assess_portfolio("demo", analytics, fund_names={}, model=None)

    abc = next(e for e in analytics.look_through if e.symbol == "ABC")
    assert report.measures.holdings_count == 2
    assert report.measures.largest_stock_weight == pytest.approx(abc.total_weight)
    assert report.summary.source is SummarySource.TEMPLATE
