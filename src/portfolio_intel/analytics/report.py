"""One combined analytics result per portfolio, for insights, chat and the API."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import pandas as pd

from portfolio_intel.analysis.correlation import correlation_clusters
from portfolio_intel.analytics.concentration import (
    effective_number_of_holdings,
    herfindahl_index,
    sector_weights,
    top_weight,
)
from portfolio_intel.analytics.look_through import (
    OTHER_ASSETS,
    OTHER_ASSETS_NAME,
    StockExposure,
    fund_overlap,
    look_through_exposures,
)
from portfolio_intel.analytics.portfolio_analysis import (
    PortfolioMarketData,
    PortfolioPerformance,
    analyze_performance,
)
from portfolio_intel.analytics.risk import DEFAULT_RISK_FREE_RATE
from portfolio_intel.analytics.risk_contribution import (
    DEFAULT_LOOKBACK_DAYS,
    risk_contributions,
)
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    VolatilityForecast,
    forecast_portfolio,
)
from portfolio_intel.portfolio import AssetType, Lot

# Holdings whose returns correlate at least this much on average count as one
# bet. Part 2 found typical correlation of 0.2-0.3 between unrelated stocks and
# 0.6-0.7 within a sector.
INDEPENDENT_BET_CORRELATION = 0.6
TOP_HOLDINGS_COUNT = 5


@dataclass(frozen=True)
class ConcentrationSummary:
    """How concentrated a set of weights is."""

    holdings_count: int
    herfindahl_index: float
    effective_holdings: float
    top_5_weight: float


@dataclass(frozen=True)
class FundOverlap:
    """Share of assets two funds in the portfolio hold in common."""

    first_fund: str
    second_fund: str
    overlap: float


@dataclass(frozen=True)
class PortfolioAnalytics:
    """Everything Part 3 measures about one portfolio.

    Attributes:
        performance: Valuation, returns, risk and benchmarks (Part 3a).
        holding_concentration: Concentration of the stocks and funds held.
        stock_concentration: Concentration after looking through funds.
        look_through: True exposure per stock, largest first.
        sector_weights: Look-through weight per Nifty 500 industry.
        independent_bets: Holdings grouped by how closely they move together.
        risk_contributions: Share of portfolio variance from each holding.
        fund_overlaps: Pairwise overlap of the funds held, largest first.
        volatility_forecast: HAR forecast of next month's volatility, or None
            when no forecasting models were supplied.
    """

    performance: PortfolioPerformance
    holding_concentration: ConcentrationSummary
    stock_concentration: ConcentrationSummary
    look_through: list[StockExposure]
    sector_weights: dict[str, float]
    independent_bets: list[list[str]]
    risk_contributions: dict[str, float]
    fund_overlaps: list[FundOverlap]
    volatility_forecast: VolatilityForecast | None


def summarize_concentration(weights: Mapping[str, float]) -> ConcentrationSummary:
    """Concentration measures for one set of weights that add up to 1."""
    return ConcentrationSummary(
        holdings_count=len(weights),
        herfindahl_index=herfindahl_index(weights),
        effective_holdings=effective_number_of_holdings(weights),
        top_5_weight=top_weight(weights, count=TOP_HOLDINGS_COUNT),
    )


def analyze_portfolio(
    lots: Sequence[Lot],
    market_data: PortfolioMarketData,
    *,
    fund_holdings: pd.DataFrame,
    isin_symbols: Mapping[str, str],
    industries: Mapping[str, str],
    as_of: date,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    volatility_models: HoldingVolatilityModels | None = None,
) -> PortfolioAnalytics:
    """Run every Part 3 measure on one portfolio, plus the Part 4 forecast.

    ``industries`` maps NSE symbols to their Nifty 500 industry; stocks outside
    that list are reported as unclassified. Without ``volatility_models`` the
    report has no volatility forecast.
    """
    performance = analyze_performance(
        lots, market_data, as_of=as_of, risk_free_rate=risk_free_rate
    )
    weights = performance.weights
    fund_codes = {
        lot.identifier for lot in lots if lot.asset_type is AssetType.MUTUAL_FUND
    }

    exposures = look_through_exposures(
        weights,
        fund_codes=fund_codes,
        fund_holdings=fund_holdings,
        isin_symbols=isin_symbols,
    )
    exposure_weights = {
        exposure.symbol: exposure.total_weight for exposure in exposures
    }
    sector_labels = {**industries, OTHER_ASSETS: OTHER_ASSETS_NAME}

    # Co-movement and risk use recent daily returns of the holdings themselves.
    daily_returns = (
        market_data.prices[list(weights)].pct_change().tail(DEFAULT_LOOKBACK_DAYS)
    )
    bets = correlation_clusters(
        daily_returns.corr(), minimum_correlation=INDEPENDENT_BET_CORRELATION
    )

    overlaps = [
        FundOverlap(first, second, fund_overlap(fund_holdings, first, second))
        for first, second in combinations(sorted(fund_codes), 2)
    ]
    overlaps.sort(key=lambda pair: pair.overlap, reverse=True)

    forecast = None
    if volatility_models is not None:
        forecast = forecast_portfolio(
            volatility_models,
            weights,
            market_data.prices,
            fund_codes=fund_codes,
            as_of=as_of,
        )

    return PortfolioAnalytics(
        performance=performance,
        holding_concentration=summarize_concentration(weights),
        stock_concentration=summarize_concentration(exposure_weights),
        look_through=exposures,
        sector_weights=sector_weights(exposure_weights, sector_labels),
        independent_bets=bets,
        risk_contributions=risk_contributions(weights, daily_returns),
        fund_overlaps=overlaps,
        volatility_forecast=forecast,
    )
