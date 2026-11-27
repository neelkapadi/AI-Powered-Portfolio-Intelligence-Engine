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
from portfolio_intel.optimization.suggestions import (
    AllocationSummary,
    summarize_allocation,
)
from portfolio_intel.portfolio import AssetType


class MissingForecastError(ValueError):
    """The analytics were built without volatility models, so no what-if is possible."""


class InvalidMoveError(ValueError):
    """A what-if move names the same holding twice or more than it holds."""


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

    def rescore_move(
        self, source: str, target: str, share: float
    ) -> tuple[AllocationSummary, AllocationSummary]:
        """Measures now and after moving ``share`` of the portfolio from source to target.

        Both are scored with the Part 6 summary, labelled "now" and "after".

        Raises:
            InvalidMoveError: The holdings are the same or unknown, or ``share``
                is not between 0 and the source's weight.
        """
        current = self.analytics.performance.weights
        if source not in current or target not in current or source == target:
            raise InvalidMoveError("Choose two different holdings in the portfolio")
        if not 0 < share <= current[source] + 1e-9:
            raise InvalidMoveError(
                f"Can move between 0% and {current[source]:.1%} out of "
                f"{self.display_name(source)}"
            )

        moved = dict(current)
        moved[source] -= share
        moved[target] += share
        now, after = (
            summarize_allocation(
                label,
                weights,
                current_weights=current,
                covariance=self.covariance,
                limits=self.limits,
                bets=self.analytics.independent_bets,
                prices=self.prices,
                holding_volatility=self.holding_volatility,
            )
            for label, weights in (("now", current), ("after", moved))
        )
        return now, after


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
