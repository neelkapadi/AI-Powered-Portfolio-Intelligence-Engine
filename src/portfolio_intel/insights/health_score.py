"""A 0-100 portfolio health score from explicit, explainable rules.

There is no labelled data saying which portfolios are "healthy", so a trained
model would only learn the labeller's opinion. Instead each criterion scores
100 at or beyond a "good" threshold, 0 at or beyond a "poor" one, and moves in
a straight line between them. Criteria are averaged into five components,
and the components are combined with fixed weights. Every threshold below
states where it comes from, so each point of the score can be explained.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from portfolio_intel.insights.measures import HealthMeasures


class Component(StrEnum):
    """The five parts of the health score."""

    DIVERSIFICATION = "Diversification"
    RISK_CONCENTRATION = "Risk concentration"
    MARKET_RISK = "Market risk"
    EFFICIENCY = "Efficiency"
    STRUCTURE = "Structure"


COMPONENT_WEIGHTS: dict[Component, float] = {
    Component.DIVERSIFICATION: 0.30,
    Component.RISK_CONCENTRATION: 0.20,
    Component.MARKET_RISK: 0.25,
    # Past performance says little about the future, so it weighs least.
    Component.EFFICIENCY: 0.15,
    Component.STRUCTURE: 0.10,
}


@dataclass(frozen=True)
class CriterionScore:
    """One measured criterion and the 0-100 score it earns."""

    name: str
    value: float
    good: float
    poor: float
    score: float


@dataclass(frozen=True)
class ComponentScore:
    """Average of a component's criteria, with the weight it carries."""

    component: Component
    weight: float
    score: float
    criteria: tuple[CriterionScore, ...]


@dataclass(frozen=True)
class HealthScore:
    """The overall score, its band and the components behind it."""

    total: float
    band: str
    components: tuple[ComponentScore, ...]


def linear_score(value: float, *, good: float, poor: float) -> float:
    """100 at ``good`` or better, 0 at ``poor`` or worse, linear in between.

    Works in both directions: ``good`` may be above or below ``poor``.
    """
    position = (value - poor) / (good - poor)
    return 100 * min(1.0, max(0.0, position))


def score_band(total: float) -> str:
    """Plain-English label for an overall score."""
    if total >= 80:
        return "Healthy"
    if total >= 60:
        return "Fair"
    if total >= 40:
        return "Needs attention"
    return "At risk"


def criteria_for(
    measures: HealthMeasures,
) -> dict[Component, list[tuple[str, float | None, float, float]]]:
    """Each component's criteria as (name, value, good, poor); None is not measured."""
    duplication = 1 - measures.independent_bets / measures.holdings_count
    worst_replay = (
        None
        if measures.worst_replay is None
        else -measures.worst_replay.portfolio_return
    )
    return {
        Component.DIVERSIFICATION: [
            # Most of the benefit of adding stocks is reached by about 20.
            ("Effective stocks after look-through", measures.effective_stocks, 20, 5),
            # Part 2: holdings correlated 0.6 or more behave as one position.
            ("Largest group moving together", measures.largest_bet_weight, 0.30, 0.80),
            ("Largest sector", measures.largest_sector_weight, 0.25, 0.50),
        ],
        Component.RISK_CONCENTRATION: [
            # SEBI caps a mutual fund's holding in one company at 10% of assets.
            ("Largest single stock", measures.largest_stock_weight, 0.10, 0.30),
            ("Largest share of risk", measures.largest_risk_share, 0.15, 0.40),
            ("Risk share above money share", measures.risk_gap, 0.02, 0.15),
        ],
        Component.MARKET_RISK: [
            # The Nifty 50's own volatility is typically 13-18% a year.
            ("Forecast volatility", measures.forecast_volatility, 0.14, 0.28),
            ("Next-month 95% VaR", measures.value_at_risk_95, 0.05, 0.10),
            # The Nifty 50 fell 37% in the COVID crash.
            ("Worst historical replay loss", worst_replay, 0.25, 0.45),
        ],
        Component.EFFICIENCY: [
            ("Sharpe ratio", measures.sharpe_ratio, 1.0, 0.0),
            ("Alpha against benchmark", measures.alpha, 0.03, -0.03),
            ("Down-market capture", measures.down_capture, 0.8, 1.2),
        ],
        Component.STRUCTURE: [
            ("Largest fund overlap", measures.largest_fund_overlap, 0.20, 0.60),
            ("Holdings duplicating another", duplication, 0.3, 0.8),
        ],
    }


def score_health(
    measures: HealthMeasures,
    *,
    weights: Mapping[Component, float] = COMPONENT_WEIGHTS,
) -> HealthScore:
    """Score a portfolio from its measures.

    Criteria without a value (no funds, or no forecast) are left out; a
    component with nothing measured is dropped and the remaining weights are
    rescaled to add up to 1.
    """
    components: list[ComponentScore] = []
    for component, criteria in criteria_for(measures).items():
        scored = tuple(
            CriterionScore(
                name, value, good, poor, linear_score(value, good=good, poor=poor)
            )
            for name, value, good, poor in criteria
            if value is not None
        )
        if not scored:
            continue
        average = sum(c.score for c in scored) / len(scored)
        components.append(
            ComponentScore(component, weights[component], average, scored)
        )

    total_weight = sum(c.weight for c in components)
    total = sum(c.weight * c.score for c in components) / total_weight
    return HealthScore(
        total=total, band=score_band(total), components=tuple(components)
    )
