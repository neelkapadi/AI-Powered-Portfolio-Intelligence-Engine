"""Everything the chat tools need about one portfolio, computed once.

The covariance and limits are prepared up front so the what-if tool can
re-score a changed set of weights instantly, with the same Part 6 method the
reallocation suggestions use.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from portfolio_intel.analytics.portfolio_analysis import PortfolioMarketData
from portfolio_intel.analytics.report import PortfolioAnalytics
from portfolio_intel.insights.assessment import HealthReport
from portfolio_intel.optimization.covariance import (
    forecast_covariance,
    shrunk_correlation,
)
from portfolio_intel.optimization.limits import (
    WeightLimits,
    build_weight_limits,
    sector_exposure_matrix,
)
from portfolio_intel.portfolio import AssetType


class MissingForecastError(ValueError):
    """The analytics were built without volatility models, so no what-if is possible."""


@dataclass(frozen=True)
class PortfolioSession:
    """One analysed portfolio, ready for questions.

    Attributes:
        name: The portfolio's name, usually its file name.
        analytics: The full Parts 3-6 report.
        health: The Part 7 score, insights and summary.
        prices: Adjusted closes and NAVs of the holdings.
        holding_volatility: HAR forecast of each holding's volatility.
        covariance: Next-month covariance forecast of the holdings.
        limits: Holding and sector limits for the holdings.
        industries: Nifty 500 industry per NSE symbol.
        fund_names: Scheme name per scheme code.
    """

    name: str
    analytics: PortfolioAnalytics
    health: HealthReport
    prices: pd.DataFrame
    holding_volatility: Mapping[str, float]
    covariance: pd.DataFrame
    limits: WeightLimits
    industries: Mapping[str, str]
    fund_names: Mapping[str, str]

    def display_name(self, identifier: str) -> str:
        """A fund's scheme name, or a stock's symbol."""
        return self.fund_names.get(identifier, identifier)


def build_session(
    name: str,
    market_data: PortfolioMarketData,
    analytics: PortfolioAnalytics,
    health: HealthReport,
    *,
    fund_holdings: pd.DataFrame,
    isin_symbols: Mapping[str, str],
    industries: Mapping[str, str],
    fund_names: Mapping[str, str],
) -> PortfolioSession:
    """Prepare a portfolio for chat.

    Raises:
        MissingForecastError: ``analytics`` has no volatility forecast.
    """
    forecast = analytics.volatility_forecast
    if forecast is None:
        raise MissingForecastError("Chat needs analytics built with volatility models")

    weights = analytics.performance.weights
    identifiers = list(weights)
    prices = market_data.prices[identifiers]
    covariance = forecast_covariance(
        forecast.holding_volatility,
        shrunk_correlation(prices, as_of=analytics.performance.as_of),
    )
    fund_codes = {
        holding.identifier
        for holding in analytics.performance.holdings
        if holding.asset_type is AssetType.MUTUAL_FUND
    }
    exposures = sector_exposure_matrix(
        identifiers,
        fund_codes=fund_codes,
        fund_holdings=fund_holdings,
        isin_symbols=isin_symbols,
        industries=industries,
    )
    return PortfolioSession(
        name=name,
        analytics=analytics,
        health=health,
        prices=prices,
        holding_volatility=forecast.holding_volatility,
        covariance=covariance,
        limits=build_weight_limits(exposures),
        industries=industries,
        fund_names=fund_names,
    )
