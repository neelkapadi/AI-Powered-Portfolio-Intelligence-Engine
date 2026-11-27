import json

import pytest

from portfolio_intel.chat.session import PortfolioSession
from portfolio_intel.chat.tools import (
    TOOLS,
    ToolArgumentError,
    explain_metric,
    find_holding,
    get_exposure,
    get_insights,
    get_reallocation,
    percent,
    what_if_move,
)
from tests.chat.session_factory import FUND_CODE, make_session


@pytest.fixture
def session() -> PortfolioSession:
    return make_session()


def test_every_tool_without_arguments_returns_json(session: PortfolioSession) -> None:
    for tool in TOOLS:
        if "required" in tool.parameters:
            continue

        result = tool.run(session, {})

        assert json.loads(json.dumps(result)) == result
        assert tool.schema()["function"]["name"] == tool.name  # pyright: ignore[reportIndexIssue]


def test_stock_exposure_adds_direct_and_fund_holdings(
    session: PortfolioSession,
) -> None:
    abc = next(e for e in session.analytics.look_through if e.symbol == "ABC")

    result = get_exposure(session, {"name": "abc"})

    assert result == {
        "stock": "ABC",
        "share_of_money_including_funds": percent(abc.total_weight),
        "share_of_money_held_directly": percent(abc.direct_weight),
        "share_of_money_through_funds": percent(abc.via_funds_weight),
        "share_of_risk_of_direct_holding": percent(
            session.analytics.risk_contributions["ABC"]
        ),
    }


def test_sector_is_found_by_part_of_its_name(session: PortfolioSession) -> None:
    result = get_exposure(session, {"name": "information"})

    assert result["sector"] == "Information Technology"
    assert result["share"] == percent(
        session.analytics.sector_weights["Information Technology"]
    )


def test_unknown_name_lists_the_known_sectors(session: PortfolioSession) -> None:
    with pytest.raises(ToolArgumentError, match="Information Technology"):
        get_exposure(session, {"name": "pharma"})


def test_fund_is_found_by_part_of_its_name(session: PortfolioSession) -> None:
    assert find_holding(session, "nifty 50") == FUND_CODE


def test_moving_ten_points_changes_both_weights_by_ten(
    session: PortfolioSession,
) -> None:
    weights = session.analytics.performance.weights

    result = what_if_move(
        session,
        {"from_holding": "ABC", "to_holding": FUND_CODE, "percentage_points": 10},
    )

    after = result["after"]
    assert isinstance(after, dict)
    assert after["ABC share of money"] == percent(weights["ABC"] - 0.10)
    assert after["UTI Nifty 50 Index Fund share of money"] == percent(
        weights[FUND_CODE] + 0.10
    )
    assert after["turnover"] == "10.0%"


@pytest.mark.parametrize("points", [0, -5, 101, "ten", True])
def test_impossible_moves_are_refused(
    session: PortfolioSession, points: object
) -> None:
    with pytest.raises(ToolArgumentError):
        what_if_move(
            session,
            {
                "from_holding": "ABC",
                "to_holding": FUND_CODE,
                "percentage_points": points,
            },
        )


def test_unknown_reallocation_method_lists_the_methods(
    session: PortfolioSession,
) -> None:
    with pytest.raises(ToolArgumentError, match="Equal risk contribution"):
        get_reallocation(session, {"method": "momentum"})


def test_definitions_come_from_the_glossary(session: PortfolioSession) -> None:
    assert "money-weighted" in str(explain_metric(session, {"term": "XIRR"}))
    with pytest.raises(ToolArgumentError, match="Known terms"):
        explain_metric(session, {"term": "price target"})


@pytest.mark.parametrize(
    ("value", "expected"), [(0.272, "27.2%"), (-0.00004, "0.0%"), (-0.012, "-1.2%")]
)
def test_percent_has_one_decimal_and_no_negative_zero(
    value: float, expected: str
) -> None:
    assert percent(value) == expected


def test_without_a_name_the_largest_exposures_are_listed(
    session: PortfolioSession,
) -> None:
    result = get_exposure(session, {})

    assert list(result["largest_stocks"]) == ["ABC"]  # pyright: ignore[reportArgumentType]
    assert "Information Technology" in result["largest_sectors"]  # pyright: ignore[reportOperatorIssue]


@pytest.mark.parametrize("term", ["VaR", "var", "HRP"])
def test_abbreviations_find_their_definitions(
    session: PortfolioSession, term: str
) -> None:
    assert explain_metric(session, {"term": term})


def test_insights_include_the_health_score(session: PortfolioSession) -> None:
    result = get_insights(session, {})

    assert str(result["health_score"]).endswith(f"({session.health.score.band})")
