"""Score, insights and summary for one portfolio, in one call."""

from collections.abc import Mapping
from dataclasses import dataclass

from portfolio_intel.analytics.report import PortfolioAnalytics
from portfolio_intel.insights.health_score import HealthScore, score_health
from portfolio_intel.insights.language_model import LanguageModel
from portfolio_intel.insights.measures import HealthMeasures, extract_measures
from portfolio_intel.insights.narrative import Summary, write_summary
from portfolio_intel.insights.rules import Insight, find_insights


@dataclass(frozen=True)
class HealthReport:
    """Everything Part 7 says about one portfolio."""

    measures: HealthMeasures
    score: HealthScore
    insights: list[Insight]
    summary: Summary


def assess_portfolio(
    name: str,
    analytics: PortfolioAnalytics,
    *,
    fund_names: Mapping[str, str],
    model: LanguageModel | None,
) -> HealthReport:
    """Score the portfolio, list its insights and summarize them.

    Without a ``model`` the summary uses the fixed template.
    """
    measures = extract_measures(analytics)
    score = score_health(measures)
    insights = find_insights(analytics, measures, fund_names=fund_names)
    return HealthReport(
        measures=measures,
        score=score,
        insights=insights,
        summary=write_summary(name, score, insights, model=model),
    )
