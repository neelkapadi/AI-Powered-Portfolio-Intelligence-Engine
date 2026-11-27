"""Build API responses from the analytics' internal results."""

import re
from pathlib import Path

from portfolio_intel.analytics.history import PORTFOLIO_LINE, trailing_returns
from portfolio_intel.analytics.look_through import NON_STOCK_LINES
from portfolio_intel.api import schemas
from portfolio_intel.api.service import StoredPortfolio

LOOK_THROUGH_LINES = 15
SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


def portfolio_name(filename: str | None) -> str:
    """A display name from an uploaded file's name, keeping only safe characters."""
    stem = Path(filename or "").stem
    cleaned = SAFE_NAME.sub("_", stem).strip("_")[:60]
    return cleaned or "uploaded"


def created(stored: StoredPortfolio) -> schemas.PortfolioCreated:
    """The response to a new portfolio."""
    analytics = stored.session.analytics
    return schemas.PortfolioCreated(
        id=stored.portfolio_id,
        name=stored.session.name,
        holdings=len(analytics.performance.weights),
        as_of=analytics.performance.as_of,
        undisclosed_funds=analytics.undisclosed_funds,
    )


def report_view(stored: StoredPortfolio) -> schemas.PortfolioReport:
    """Valuation, performance and composition of one portfolio."""
    session = stored.session
    analytics = session.analytics
    performance = analytics.performance
    return schemas.PortfolioReport(
        id=stored.portfolio_id,
        name=session.name,
        as_of=performance.as_of,
        market_value_inr=performance.market_value_inr,
        cost_basis_inr=performance.cost_basis_inr,
        unrealized_gain_inr=performance.unrealized_gain_inr,
        xirr=performance.xirr,
        time_weighted_cagr=performance.time_weighted_cagr,
        annualized_volatility=performance.risk.annualized_volatility,
        sharpe_ratio=performance.risk.sharpe_ratio,
        sortino_ratio=performance.risk.sortino_ratio,
        max_drawdown=performance.risk.max_drawdown,
        primary_benchmark=performance.primary_benchmark,
        benchmarks=[
            schemas.Benchmark.model_validate(b) for b in performance.benchmarks
        ],
        holdings=[
            schemas.Holding(
                identifier=h.identifier,
                name=session.display_name(h.identifier),
                asset_type=h.asset_type.value,
                quantity=h.quantity,
                market_value_inr=h.market_value_inr,
                unrealized_gain_inr=h.unrealized_gain_inr,
                weight=performance.weights[h.identifier],
                risk_share=analytics.risk_contributions[h.identifier],
            )
            for h in performance.holdings
        ],
        look_through=[
            schemas.Exposure(
                symbol=e.symbol,
                name=NON_STOCK_LINES.get(e.symbol, e.symbol),
                direct_weight=e.direct_weight,
                via_funds_weight=e.via_funds_weight,
                total_weight=e.total_weight,
            )
            for e in analytics.look_through[:LOOK_THROUGH_LINES]
        ],
        sector_weights=analytics.sector_weights,
        independent_bets=analytics.independent_bets,
        fund_overlaps=[
            schemas.FundOverlap.model_validate(o) for o in analytics.fund_overlaps
        ],
        undisclosed_funds=analytics.undisclosed_funds,
    )


def performance_view(stored: StoredPortfolio) -> schemas.PerformanceHistory:
    """Growth against the benchmarks and returns over recent periods."""
    session = stored.session
    performance = session.analytics.performance
    history = performance.growth_history

    # Lines first (the portfolio, then each benchmark), then holdings by value.
    returns: list[schemas.TrailingReturns] = []
    for line, by_period in trailing_returns(history).items():
        kind = "portfolio" if line == PORTFOLIO_LINE else "benchmark"
        returns.append(schemas.TrailingReturns(name=line, kind=kind, returns=by_period))
    holding_ids = [h.identifier for h in performance.holdings]
    for identifier, by_period in trailing_returns(session.prices[holding_ids]).items():
        returns.append(
            schemas.TrailingReturns(
                name=session.display_name(identifier),
                kind="holding",
                returns=by_period,
            )
        )

    return schemas.PerformanceHistory(
        dates=list(history.index),
        growth={str(line): history[line].tolist() for line in history.columns},
        trailing_returns=returns,
    )


def health_view(stored: StoredPortfolio) -> schemas.HealthReport:
    """Score, insights and summary."""
    health_report = stored.session.health
    score = health_report.score
    return schemas.HealthReport(
        total=score.total,
        band=score.band,
        components=[
            schemas.Component(
                component=str(c.component),
                weight=c.weight,
                score=c.score,
                criteria=[schemas.Criterion.model_validate(k) for k in c.criteria],
            )
            for c in score.components
        ],
        insights=[
            schemas.Insight(
                category=i.category,
                severity=i.severity.name,
                title=i.title,
                detail=i.detail,
                action=i.action,
            )
            for i in health_report.insights
        ],
        summary=schemas.Summary(
            text=health_report.summary.text, source=str(health_report.summary.source)
        ),
    )


def risk_view(stored: StoredPortfolio) -> schemas.RiskReport:
    """Forecast volatility, simulated losses and stress tests."""
    analytics = stored.session.analytics
    return schemas.RiskReport(
        forecast_volatility=(
            analytics.volatility_forecast.portfolio_volatility
            if analytics.volatility_forecast
            else 0.0
        ),
        holding_forecast_volatility=dict(stored.session.holding_volatility),
        tail_risk=(
            schemas.TailRisk.model_validate(analytics.tail_risk)
            if analytics.tail_risk
            else None
        ),
        tail_risk_doubled_volatility=(
            schemas.TailRisk.model_validate(analytics.tail_risk_doubled_volatility)
            if analytics.tail_risk_doubled_volatility
            else None
        ),
        stress_tests=[
            schemas.StressResult(
                scenario=s.scenario,
                portfolio_return=s.portfolio_return,
                market_return=s.market_return,
                proxied_holdings=list(s.proxied_holdings),
            )
            for s in analytics.stress_tests
        ],
    )
