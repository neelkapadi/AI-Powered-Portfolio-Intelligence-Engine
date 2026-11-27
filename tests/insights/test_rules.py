import pytest

from portfolio_intel.insights.rules import (
    Severity,
    down_capture_insight,
    independent_bets_insight,
    many_holdings_insight,
    rupees,
    sector_insight,
)
from tests.insights.measures_factory import make_measures


def test_rupees_are_rounded_to_the_nearest_hundred() -> None:
    assert rupees(68_149.0) == "Rs 68,100"


@pytest.mark.parametrize(
    ("weight", "severity"),
    [
        (0.30, None),
        (0.35, Severity.MEDIUM),
        (0.50, Severity.MEDIUM),
        (0.81, Severity.HIGH),
    ],
)
def test_sector_above_thirty_percent_is_flagged(
    weight: float, severity: Severity | None
) -> None:
    insight = sector_insight(
        make_measures(largest_sector="IT", largest_sector_weight=weight)
    )

    assert (insight.severity if insight else None) == severity


def test_sector_insight_quotes_the_sector_and_weight() -> None:
    insight = sector_insight(
        make_measures(
            largest_sector="Information Technology", largest_sector_weight=0.813
        )
    )

    assert insight is not None
    assert insight.title == "Information Technology is 81.3% of the portfolio"


def test_holdings_moving_together_are_counted_as_bets() -> None:
    insight = independent_bets_insight(
        make_measures(holdings_count=7, independent_bets=2, largest_bet_weight=0.925)
    )

    assert insight is not None
    assert insight.severity is Severity.HIGH
    assert insight.title == "7 holdings behave like 2 independent bets"


def test_spread_out_bets_give_no_insight() -> None:
    assert independent_bets_insight(make_measures(largest_bet_weight=0.45)) is None


def test_many_small_holdings_are_flagged_only_when_they_add_little() -> None:
    crowded = make_measures(holdings_count=32, effective_stocks=12.0)
    spread = make_measures(holdings_count=32, effective_stocks=20.0)

    insight = many_holdings_insight(crowded)

    assert insight is not None
    assert insight.title == "32 holdings behave like 12.0 equal-sized stocks"
    assert many_holdings_insight(spread) is None


def test_falling_harder_than_the_benchmark_is_flagged() -> None:
    insight = down_capture_insight(make_measures(down_capture=1.34))

    assert insight is not None
    assert "1.34 times" in insight.title
    assert down_capture_insight(make_measures(down_capture=1.05)) is None
