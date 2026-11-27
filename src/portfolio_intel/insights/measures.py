"""The handful of numbers the health score and insights are built from.

Each one is read from the analytics report in one place, so the score and the
insights always describe the portfolio with the same figures.
"""

from dataclasses import dataclass

from portfolio_intel.analytics.concentration import UNCLASSIFIED_SECTOR
from portfolio_intel.analytics.look_through import OTHER_ASSETS, OTHER_ASSETS_NAME
from portfolio_intel.analytics.report import PortfolioAnalytics
from portfolio_intel.simulation.stress import HISTORICAL_SCENARIOS, StressResult

HISTORICAL_SCENARIO_NAMES = frozenset(
    scenario.name for scenario in HISTORICAL_SCENARIOS
)


@dataclass(frozen=True)
class HealthMeasures:
    """Headline numbers of one portfolio; None where the report has no estimate.

    Attributes:
        holdings_count: Stocks and funds held.
        effective_stocks: Equal-sized stocks giving the same concentration,
            after looking through funds.
        independent_bets: Groups of holdings that move together.
        largest_bet_weight: Weight of the largest such group.
        largest_stock / largest_stock_weight: Largest single stock after
            looking through funds.
        largest_sector / largest_sector_weight: Largest Nifty 500 industry
            after looking through funds.
        largest_risk_holding / largest_risk_share: Holding with the largest
            share of portfolio variance.
        risk_gap_holding / risk_gap: Holding whose share of risk most exceeds
            its share of money, and by how much.
        forecast_volatility: Next month's annualized volatility forecast.
        value_at_risk_95: Simulated next-month loss exceeded one month in 20.
        worst_replay: Historical stress scenario with the largest loss.
        sharpe_ratio, alpha, down_capture: Past efficiency against the primary
            benchmark.
        largest_fund_overlap: Largest share of assets two held funds share.
    """

    holdings_count: int
    effective_stocks: float
    independent_bets: int
    largest_bet_weight: float
    largest_stock: str | None
    largest_stock_weight: float
    largest_sector: str | None
    largest_sector_weight: float
    largest_risk_holding: str
    largest_risk_share: float
    risk_gap_holding: str
    risk_gap: float
    forecast_volatility: float | None
    value_at_risk_95: float | None
    worst_replay: StressResult | None
    sharpe_ratio: float
    alpha: float
    down_capture: float
    largest_fund_overlap: float | None


def extract_measures(analytics: PortfolioAnalytics) -> HealthMeasures:
    """Read the headline numbers from a full analytics report."""
    performance = analytics.performance
    weights = performance.weights

    # Foreign shares, bonds and cash are not a single stock or a sector.
    stocks = [e for e in analytics.look_through if e.symbol != OTHER_ASSETS]
    sectors = {
        sector: weight
        for sector, weight in analytics.sector_weights.items()
        if sector not in {OTHER_ASSETS_NAME, UNCLASSIFIED_SECTOR}
    }
    largest_sector = max(sectors, key=sectors.__getitem__) if sectors else None

    risk = analytics.risk_contributions
    largest_risk_holding = max(risk, key=risk.__getitem__)
    risk_gap_holding = max(risk, key=lambda i: risk[i] - weights[i])

    replays = [
        result
        for result in analytics.stress_tests
        if result.scenario in HISTORICAL_SCENARIO_NAMES
    ]
    primary = next(
        comparison
        for comparison in performance.benchmarks
        if comparison.benchmark_name == performance.primary_benchmark
    )

    return HealthMeasures(
        holdings_count=len(weights),
        effective_stocks=analytics.stock_concentration.effective_holdings,
        independent_bets=len(analytics.independent_bets),
        largest_bet_weight=max(
            sum(weights[i] for i in group) for group in analytics.independent_bets
        ),
        largest_stock=stocks[0].symbol if stocks else None,
        largest_stock_weight=stocks[0].total_weight if stocks else 0.0,
        largest_sector=largest_sector,
        largest_sector_weight=sectors[largest_sector] if largest_sector else 0.0,
        largest_risk_holding=largest_risk_holding,
        largest_risk_share=risk[largest_risk_holding],
        risk_gap_holding=risk_gap_holding,
        risk_gap=risk[risk_gap_holding] - weights[risk_gap_holding],
        forecast_volatility=(
            None
            if analytics.volatility_forecast is None
            else analytics.volatility_forecast.portfolio_volatility
        ),
        value_at_risk_95=(
            None
            if analytics.tail_risk is None
            else analytics.tail_risk.value_at_risk_95
        ),
        worst_replay=min(replays, key=lambda r: r.portfolio_return)
        if replays
        else None,
        sharpe_ratio=performance.risk.sharpe_ratio,
        alpha=primary.alpha,
        down_capture=primary.down_capture,
        largest_fund_overlap=(
            analytics.fund_overlaps[0].overlap if analytics.fund_overlaps else None
        ),
    )
