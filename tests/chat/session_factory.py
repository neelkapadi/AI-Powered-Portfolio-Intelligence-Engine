"""A small synthetic chat session: stock ABC and a fund holding 60% ABC."""

from fractions import Fraction

import pandas as pd

from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.analytics.report import analyze_portfolio
from portfolio_intel.chat.session import PortfolioSession, build_session
from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    return_panel,
)
from portfolio_intel.insights.assessment import assess_portfolio
from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from tests.analytics.test_portfolio_analysis import (
    AS_OF,
    BONUS_DAY,
    make_lots,
    make_tables,
)

ABC_ISIN = "INE000A01011"
FUND_CODE = "120716"
FUND_NAMES = {FUND_CODE: "UTI Nifty 50 Index Fund"}
INDUSTRIES = {"ABC": "Information Technology"}


def make_session() -> PortfolioSession:
    """Analyse the two-holding portfolio and prepare it for chat."""
    price_table, index_table, fund = make_tables()
    lots = make_lots()
    market_data = build_market_data(
        lots,
        price_table=price_table,
        index_table=index_table,
        corporate_actions=[
            CorporateAction("ABC", BONUS_DAY, ActionKind.BONUS, Fraction(1, 2))
        ],
        nav_histories={FUND_CODE: fund},
        as_of=AS_OF,
    )
    har = HarModel()
    har.fit(return_panel(market_data.prices))
    fund_holdings = pd.DataFrame(
        {"scheme_code": [FUND_CODE], "isin": [ABC_ISIN], "weight": [0.60]}
    )
    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries=INDUSTRIES,
        as_of=AS_OF,
        volatility_models=HoldingVolatilityModels(stocks=har, funds=har),
    )
    health = assess_portfolio("demo", analytics, fund_names=FUND_NAMES, model=None)
    return build_session(
        "demo",
        market_data,
        analytics,
        health,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries=INDUSTRIES,
        fund_names=FUND_NAMES,
    )
