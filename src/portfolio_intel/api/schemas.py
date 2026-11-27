"""Request and response bodies: the API's contract with its clients.

Money amounts are ``Decimal`` and serialized as strings, so no client sees a
binary-float rupee value. Weights, returns and other statistics are plain
numbers (fractions, so 0.272 means 27.2%). Responses that suggest changes
carry the disclaimer.
"""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from portfolio_intel.disclaimer import DISCLAIMER


class ApiModel(BaseModel):
    """Base for response models that are filled from the analytics' dataclasses."""

    model_config = ConfigDict(from_attributes=True)


class ServiceStatus(ApiModel):
    status: str
    data_as_of: date
    portfolios_loaded: int
    chat_available: bool
    summaries_by: str


class PortfolioCreated(ApiModel):
    id: str
    name: str
    holdings: int
    as_of: date
    undisclosed_funds: list[str] = Field(
        description="Funds whose holdings are not on file, so not looked through"
    )


class Holding(ApiModel):
    identifier: str
    name: str
    asset_type: str
    quantity: Decimal
    market_value_inr: Decimal
    unrealized_gain_inr: Decimal
    weight: float
    risk_share: float


class Exposure(ApiModel):
    symbol: str
    name: str = Field(description="The symbol, or a description for non-stock lines")
    direct_weight: float
    via_funds_weight: float
    total_weight: float


class Benchmark(ApiModel):
    benchmark_name: str
    beta: float
    alpha: float
    r_squared: float
    tracking_error: float
    up_capture: float
    down_capture: float


class FundOverlap(ApiModel):
    first_fund: str
    second_fund: str
    overlap: float


class PortfolioReport(ApiModel):
    id: str
    name: str
    as_of: date
    market_value_inr: Decimal
    cost_basis_inr: Decimal
    unrealized_gain_inr: Decimal
    xirr: float
    time_weighted_cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float | None
    max_drawdown: float
    primary_benchmark: str
    benchmarks: list[Benchmark]
    holdings: list[Holding]
    look_through: list[Exposure] = Field(description="Largest exposures first")
    sector_weights: dict[str, float]
    independent_bets: list[list[str]]
    fund_overlaps: list[FundOverlap]
    undisclosed_funds: list[str]


class TrailingReturns(ApiModel):
    name: str
    kind: str = Field(description="portfolio, benchmark or holding")
    returns: dict[str, float | None] = Field(
        description="Change over each recent period; null when history is shorter"
    )


class PerformanceHistory(ApiModel):
    dates: list[date] = Field(description="Trading days since the first purchase")
    growth: dict[str, list[float]] = Field(
        description="Value of one rupee invested on the first day, per line"
    )
    trailing_returns: list[TrailingReturns] = Field(
        description="The portfolio, then the benchmarks, then each holding"
    )


class Criterion(ApiModel):
    name: str
    value: float
    good: float
    poor: float
    score: float


class Component(ApiModel):
    component: str
    weight: float
    score: float
    criteria: list[Criterion]


class Insight(ApiModel):
    category: str
    severity: str
    title: str
    detail: str
    action: str


class Summary(ApiModel):
    text: str
    source: str


class HealthReport(ApiModel):
    total: float
    band: str
    components: list[Component]
    insights: list[Insight]
    summary: Summary
    disclaimer: str = DISCLAIMER


class TailRisk(ApiModel):
    value_at_risk_95: float
    expected_shortfall_95: float
    value_at_risk_99: float
    expected_shortfall_99: float
    probability_large_loss: float
    normal_value_at_risk_99: float
    paths: int


class StressResult(ApiModel):
    scenario: str
    portfolio_return: float
    market_return: float | None
    proxied_holdings: list[str]


class RiskReport(ApiModel):
    forecast_volatility: float
    holding_forecast_volatility: dict[str, float]
    tail_risk: TailRisk | None
    tail_risk_doubled_volatility: TailRisk | None
    stress_tests: list[StressResult]


class Allocation(ApiModel):
    method: str
    weights: dict[str, float]
    forecast_volatility: float
    value_at_risk_95: float | None
    largest_sector: str | None
    largest_sector_weight: float
    effective_holdings: float
    largest_bet_weight: float
    risk_contributions: dict[str, float]
    turnover: float
    limit_breaches: list[str]


class Reallocation(ApiModel):
    holding_cap: float
    sector_cap: float
    preferred_sector_cap: float
    allocations: list[Allocation] = Field(description="Current weights first")
    disclaimer: str = DISCLAIMER


class WhatIfRequest(BaseModel):
    from_holding: str = Field(min_length=1, max_length=40)
    to_holding: str = Field(min_length=1, max_length=40)
    percentage_points: float = Field(
        gt=0, le=100, description="5 means 5% of the portfolio"
    )


class WhatIfResult(ApiModel):
    amount_inr_estimate: float = Field(description="Approximate, at today's value")
    now: Allocation
    after: Allocation
    disclaimer: str = DISCLAIMER


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class ChatResponse(ApiModel):
    answer: str
    outcome: str
    tools_used: list[str]


class ErrorBody(BaseModel):
    detail: str
    problems: list[str] = []
