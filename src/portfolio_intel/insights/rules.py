"""Specific, numbered findings about one portfolio, most serious first.

Each rule looks at one aspect of the analytics and returns an insight only
when there is something worth saying. Every number in an insight comes from
the report, already formatted, so a summary written from insights cannot
need a figure the report does not contain.

Suggestions describe directions, not orders: no quantities, no new
securities, and the rupee amounts are estimates at today's value.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum

from portfolio_intel.analytics.report import PortfolioAnalytics
from portfolio_intel.insights.measures import HISTORICAL_SCENARIO_NAMES, HealthMeasures
from portfolio_intel.optimization.allocation import AllocationMethod

# SEBI caps a mutual fund's holding in one company at 10% of its assets.
SINGLE_STOCK_LIMIT = 0.10
SECTOR_LIMIT = 0.30
RISK_GAP_LIMIT = 0.05
LARGEST_BET_LIMIT = 0.50
FUND_OVERLAP_LIMIT = 0.40
MANY_HOLDINGS = 20
HIGH_VALUE_AT_RISK = 0.08
STRESS_EXCESS_LOSS = 0.05
HIGH_DOWN_CAPTURE = 1.10
# A reallocation must cut forecast volatility by at least this share to be worth suggesting.
MEANINGFUL_RISK_CUT = 0.05


class Severity(IntEnum):
    """How urgently an insight deserves attention; higher is more urgent."""

    INFO = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4


@dataclass(frozen=True)
class Insight:
    """One finding: what is true, why it matters and what could be done."""

    category: str
    severity: Severity
    title: str
    detail: str
    action: str


def rupees(amount: float) -> str:
    """Approximate rupee figure rounded to the nearest hundred, e.g. Rs 68,200."""
    return f"Rs {round(amount, -2):,.0f}"


def single_stock_insight(
    analytics: PortfolioAnalytics, measures: HealthMeasures
) -> Insight | None:
    """One company is a large share of the money, directly and through funds."""
    if (
        measures.largest_stock is None
        or measures.largest_stock_weight <= SINGLE_STOCK_LIMIT
    ):
        return None
    exposure = next(
        e for e in analytics.look_through if e.symbol == measures.largest_stock
    )
    return Insight(
        category="Concentration",
        severity=Severity.HIGH if exposure.total_weight > 0.20 else Severity.MEDIUM,
        title=(
            f"{exposure.symbol} is {exposure.total_weight:.1%} of the portfolio "
            "after looking through funds"
        ),
        detail=(
            f"{exposure.direct_weight:.1%} is held directly and "
            f"{exposure.via_funds_weight:.1%} through mutual funds."
            if exposure.via_funds_weight >= 0.005
            else "It is held directly."
        ),
        action=(
            f"Keeping any one company near {SINGLE_STOCK_LIMIT:.0%} limits the damage "
            "from one bad result (SEBI applies the same limit to each company "
            "inside a mutual fund)."
        ),
    )


def sector_insight(measures: HealthMeasures) -> Insight | None:
    """One industry dominates the portfolio after looking through funds."""
    if (
        measures.largest_sector is None
        or measures.largest_sector_weight <= SECTOR_LIMIT
    ):
        return None
    return Insight(
        category="Concentration",
        severity=Severity.HIGH
        if measures.largest_sector_weight > 0.50
        else Severity.MEDIUM,
        title=(
            f"{measures.largest_sector} is {measures.largest_sector_weight:.1%} "
            "of the portfolio"
        ),
        detail="Stocks in one industry tend to fall together on the same news.",
        action=f"Spreading across industries keeps any one below about {SECTOR_LIMIT:.0%}.",
    )


def risk_gap_insight(
    analytics: PortfolioAnalytics, measures: HealthMeasures
) -> Insight | None:
    """A holding carries far more of the risk than of the money."""
    if measures.risk_gap < RISK_GAP_LIMIT:
        return None
    holding = measures.risk_gap_holding
    money = analytics.performance.weights[holding]
    risk = analytics.risk_contributions[holding]
    return Insight(
        category="Risk concentration",
        severity=Severity.HIGH if measures.risk_gap >= 0.10 else Severity.MEDIUM,
        title=f"{holding} is {money:.1%} of the money but {risk:.1%} of the risk",
        detail="It is more volatile than the rest, or moves with them more closely.",
        action="Trimming it moves the portfolio's risk closer to where its money is.",
    )


def independent_bets_insight(measures: HealthMeasures) -> Insight | None:
    """Many holdings move together, so they diversify less than their count suggests."""
    if (
        measures.largest_bet_weight <= LARGEST_BET_LIMIT
        or measures.independent_bets >= measures.holdings_count
    ):
        return None
    return Insight(
        category="Diversification",
        severity=Severity.HIGH
        if measures.largest_bet_weight > 0.75
        else Severity.MEDIUM,
        title=(
            f"{measures.holdings_count} holdings behave like "
            f"{measures.independent_bets} independent bets"
        ),
        detail=(
            f"The largest group of holdings that move together holds "
            f"{measures.largest_bet_weight:.1%} of the money."
        ),
        action="Holdings that respond to different things diversify; similar ones do not.",
    )


def fund_overlap_insight(
    analytics: PortfolioAnalytics, fund_names: Mapping[str, str]
) -> Insight | None:
    """Two funds own largely the same stocks."""
    if (
        not analytics.fund_overlaps
        or analytics.fund_overlaps[0].overlap <= FUND_OVERLAP_LIMIT
    ):
        return None
    pair = analytics.fund_overlaps[0]
    return Insight(
        category="Structure",
        severity=Severity.HIGH if pair.overlap > 0.60 else Severity.MEDIUM,
        title=(
            f"{fund_names.get(pair.first_fund, pair.first_fund)} and "
            f"{fund_names.get(pair.second_fund, pair.second_fund)} hold "
            f"{pair.overlap:.1%} of their assets in common"
        ),
        detail="Paying two expense ratios buys largely the same portfolio twice.",
        action="One fund of each style is usually enough.",
    )


def undisclosed_funds_insight(
    analytics: PortfolioAnalytics, fund_names: Mapping[str, str]
) -> Insight | None:
    """Funds whose holdings are not on file, so their stocks are not counted."""
    if not analytics.undisclosed_funds:
        return None
    names = ", ".join(
        fund_names.get(code, code) for code in analytics.undisclosed_funds
    )
    share = sum(
        analytics.performance.weights[code] for code in analytics.undisclosed_funds
    )
    return Insight(
        category="Data",
        severity=Severity.INFO,
        title=f"Holdings are not on file for {names} ({share:.1%} of the portfolio)",
        detail=(
            "Their stocks and sectors are not included in concentration, sector "
            "and overlap figures."
        ),
        action="Adding the funds' monthly portfolio disclosures completes the picture.",
    )


def many_holdings_insight(measures: HealthMeasures) -> Insight | None:
    """Many positions add complexity without adding much diversification."""
    if (
        measures.holdings_count < MANY_HOLDINGS
        or measures.effective_stocks >= measures.holdings_count / 2
    ):
        return None
    return Insight(
        category="Structure",
        severity=Severity.LOW,
        title=(
            f"{measures.holdings_count} holdings behave like "
            f"{measures.effective_stocks:.1f} equal-sized stocks"
        ),
        detail="Small positions add tracking work but little diversification.",
        action="Fewer, deliberately sized positions are easier to follow.",
    )


def tail_risk_insight(
    analytics: PortfolioAnalytics, measures: HealthMeasures
) -> Insight | None:
    """What a bad month could cost, in percent and approximate rupees."""
    if measures.value_at_risk_95 is None:
        return None
    value = float(analytics.performance.market_value_inr)
    loss = measures.value_at_risk_95
    return Insight(
        category="Market risk",
        severity=Severity.MEDIUM if loss > HIGH_VALUE_AT_RISK else Severity.INFO,
        title=(
            f"In a bad month (1 in 20) the portfolio could lose {loss:.1%}, "
            f"about {rupees(loss * value)}"
        ),
        detail="Estimated from 10,000 simulated months at today's forecast volatility.",
        action="Check that a loss of this size would not force a sale.",
    )


def stress_insight(analytics: PortfolioAnalytics) -> Insight | None:
    """A past episode that would hurt this portfolio far more than the market."""
    replays = [
        r
        for r in analytics.stress_tests
        if r.scenario in HISTORICAL_SCENARIO_NAMES and r.market_return is not None
    ]
    if not replays:
        return None
    worst = min(replays, key=lambda r: r.portfolio_return - (r.market_return or 0.0))
    market = worst.market_return or 0.0
    if worst.portfolio_return - market > -STRESS_EXCESS_LOSS:
        return None
    return Insight(
        category="Market risk",
        severity=Severity.MEDIUM,
        title=(
            f"In the {worst.scenario} replay this portfolio loses "
            f"{-worst.portfolio_return:.1%}, against {-market:.1%} for the Nifty 50"
        ),
        detail="Today's holdings, replayed through that episode.",
        action="Know which kind of event hurts this portfolio most.",
    )


def down_capture_insight(measures: HealthMeasures) -> Insight | None:
    """The portfolio has fallen more than its benchmark on down days."""
    if measures.down_capture <= HIGH_DOWN_CAPTURE:
        return None
    return Insight(
        category="Efficiency",
        severity=Severity.MEDIUM,
        title=f"On falling days the portfolio has dropped {measures.down_capture:.2f} times as much as its benchmark",
        detail="Gains in rising markets have come with deeper losses in falling ones.",
        action="Expect larger swings than the index in both directions.",
    )


def reallocation_insight(
    analytics: PortfolioAnalytics, measures: HealthMeasures
) -> Insight | None:
    """What equal risk contribution would change, or why reweighting cannot help."""
    if analytics.reallocation is None:
        return None
    by_method = {a.method: a for a in analytics.reallocation.allocations}
    current = analytics.reallocation.allocations[0]
    equal_risk = by_method[AllocationMethod.EQUAL_RISK.value]
    cut = 1 - equal_risk.forecast_volatility / current.forecast_volatility
    if cut >= MEANINGFUL_RISK_CUT:
        return Insight(
            category="Suggestion",
            severity=Severity.INFO,
            title=(
                "Reweighting the same holdings by equal risk contribution would cut "
                f"forecast volatility from {current.forecast_volatility:.1%} to "
                f"{equal_risk.forecast_volatility:.1%}"
            ),
            detail=f"It would mean trading {equal_risk.turnover:.1%} of the portfolio.",
            action=(
                "Moving gradually, or directing new money to the underweight "
                "holdings, avoids selling costs and capital-gains tax."
            ),
        )
    if measures.largest_bet_weight > 0.70:
        return Insight(
            category="Suggestion",
            severity=Severity.INFO,
            title=(
                "Reweighting the same holdings barely lowers risk "
                f"({current.forecast_volatility:.1%} to "
                f"{equal_risk.forecast_volatility:.1%} forecast volatility)"
            ),
            detail="The holdings move together, so no mix of them diversifies.",
            action="Lowering risk here needs holdings that behave differently.",
        )
    return None


def find_insights(
    analytics: PortfolioAnalytics,
    measures: HealthMeasures,
    *,
    fund_names: Mapping[str, str],
) -> list[Insight]:
    """Every insight that applies, most severe first (rule order breaks ties).

    ``fund_names`` maps scheme codes to readable names; unknown codes are shown
    as they are.
    """
    candidates = [
        single_stock_insight(analytics, measures),
        sector_insight(measures),
        independent_bets_insight(measures),
        risk_gap_insight(analytics, measures),
        fund_overlap_insight(analytics, fund_names),
        many_holdings_insight(measures),
        stress_insight(analytics),
        down_capture_insight(measures),
        tail_risk_insight(analytics, measures),
        reallocation_insight(analytics, measures),
        undisclosed_funds_insight(analytics, fund_names),
    ]
    found = [insight for insight in candidates if insight is not None]
    return sorted(found, key=lambda insight: insight.severity, reverse=True)
