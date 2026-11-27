from fractions import Fraction

import pandas as pd
import pytest

from portfolio_intel.analytics.look_through import (
    OTHER_ASSETS,
    OTHER_ASSETS_NAME,
    UNDISCLOSED_FUNDS,
    UNDISCLOSED_FUNDS_NAME,
)
from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.analytics.report import analyze_portfolio
from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    return_panel,
)
from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from tests.analytics.test_portfolio_analysis import (
    AS_OF,
    BONUS_DAY,
    make_lots,
    make_tables,
)

ABC_ISIN = "INE000A01011"


def test_full_report_combines_performance_and_hidden_risks() -> None:
    price_table, index_table, fund = make_tables()
    # The fund holds 60% in ABC (also held directly) and 40% in cash.
    fund_holdings = pd.DataFrame(
        {"scheme_code": ["120716"], "isin": [ABC_ISIN], "weight": [0.60]}
    )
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

    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries={"ABC": "Information Technology"},
        as_of=AS_OF,
    )

    weights = analytics.performance.weights
    abc = next(e for e in analytics.look_through if e.symbol == "ABC")
    assert abc.direct_weight == pytest.approx(weights["ABC"])
    assert abc.via_funds_weight == pytest.approx(0.60 * weights["120716"])
    assert analytics.sector_weights[OTHER_ASSETS_NAME] == pytest.approx(
        0.40 * weights["120716"]
    )
    assert {e.symbol for e in analytics.look_through} == {"ABC", OTHER_ASSETS}
    # Stock and fund both track the same index, so they are one bet.
    assert [set(group) for group in analytics.independent_bets] == [{"ABC", "120716"}]
    assert sum(analytics.risk_contributions.values()) == pytest.approx(1.0)
    assert analytics.holding_concentration.holdings_count == 2
    assert analytics.fund_overlaps == []
    assert analytics.volatility_forecast is None
    assert analytics.reallocation is None


def test_report_includes_a_forecast_when_models_are_given() -> None:
    price_table, index_table, fund = make_tables()
    fund_holdings = pd.DataFrame(
        {"scheme_code": ["120716"], "isin": [ABC_ISIN], "weight": [0.60]}
    )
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
    models = HoldingVolatilityModels(stocks=har, funds=har)

    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries={},
        as_of=AS_OF,
        volatility_models=models,
    )

    forecast = analytics.volatility_forecast
    assert forecast is not None
    assert set(forecast.holding_volatility) == {"ABC", "120716"}
    assert (
        0 < forecast.portfolio_volatility <= max(forecast.holding_volatility.values())
    )
    # Two holdings capped at 50% each leave the constrained methods no choice.
    reallocation = analytics.reallocation
    assert reallocation is not None
    assert reallocation.holding_cap == pytest.approx(0.5)
    by_method = {a.method: a.weights for a in reallocation.allocations}
    assert by_method["Minimum variance"] == pytest.approx({"ABC": 0.5, "120716": 0.5})


def test_short_history_gives_no_tail_risk_but_still_stress_tests() -> None:
    price_table, index_table, fund = make_tables()
    fund_holdings = pd.DataFrame(
        {"scheme_code": ["120716"], "isin": [ABC_ISIN], "weight": [0.60]}
    )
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

    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries={"ABC": "Information Technology"},
        as_of=AS_OF,
        volatility_models=HoldingVolatilityModels(stocks=har, funds=har),
    )

    # 120 days of history is too little to simulate, so no estimate is made.
    assert analytics.tail_risk is None
    # Past episodes predate the data and are skipped; the two shocks remain.
    names = [result.scenario for result in analytics.stress_tests]
    assert names == ["Nifty 50 -10%", "Information Technology -20%"]


def test_fund_without_disclosed_holdings_is_reported_not_fatal() -> None:
    price_table, index_table, fund = make_tables()
    # Holdings are on file for a different fund only.
    fund_holdings = pd.DataFrame(
        {"scheme_code": ["999999"], "isin": [ABC_ISIN], "weight": [0.60]}
    )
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

    analytics = analyze_portfolio(
        lots,
        market_data,
        fund_holdings=fund_holdings,
        isin_symbols={ABC_ISIN: "ABC"},
        industries={"ABC": "Information Technology"},
        as_of=AS_OF,
        volatility_models=HoldingVolatilityModels(stocks=har, funds=har),
    )

    assert analytics.undisclosed_funds == ["120716"]
    undisclosed = next(
        e for e in analytics.look_through if e.symbol == UNDISCLOSED_FUNDS
    )
    assert undisclosed.total_weight == pytest.approx(
        analytics.performance.weights["120716"]
    )
    assert analytics.sector_weights[UNDISCLOSED_FUNDS_NAME] == pytest.approx(
        undisclosed.total_weight
    )
    assert analytics.reallocation is not None
