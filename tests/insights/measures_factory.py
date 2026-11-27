"""Synthetic health measures for tests: a well-diversified portfolio by default."""

from dataclasses import replace

from portfolio_intel.insights.measures import HealthMeasures
from portfolio_intel.simulation.stress import StressResult

GOOD_MEASURES = HealthMeasures(
    holdings_count=20,
    effective_stocks=25.0,
    independent_bets=18,
    largest_bet_weight=0.20,
    largest_stock="ABC",
    largest_stock_weight=0.05,
    largest_sector="Banks",
    largest_sector_weight=0.20,
    largest_risk_holding="ABC",
    largest_risk_share=0.10,
    risk_gap_holding="ABC",
    risk_gap=0.01,
    forecast_volatility=0.12,
    value_at_risk_95=0.04,
    worst_replay=StressResult("COVID crash (Feb-Mar 2020)", -0.20, -0.37, ()),
    sharpe_ratio=1.2,
    alpha=0.05,
    down_capture=0.7,
    largest_fund_overlap=0.10,
)


def make_measures(**changes: object) -> HealthMeasures:
    """The good portfolio with some measures changed."""
    return replace(GOOD_MEASURES, **changes)  # pyright: ignore[reportArgumentType]
