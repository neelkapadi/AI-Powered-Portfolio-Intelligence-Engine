"""Assemble market data for a portfolio and run every Part 3a measure on it."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import pandas as pd

from portfolio_intel.analysis.returns import compound_annual_growth_rate
from portfolio_intel.analytics.benchmark import (
    BenchmarkComparison,
    compare_with_benchmark,
    primary_benchmark,
)
from portfolio_intel.analytics.history import growth_comparison
from portfolio_intel.analytics.performance import (
    growth_index,
    investor_cash_flows,
    portfolio_value_history,
    purchase_cash_flows,
    time_weighted_returns,
    xirr,
)
from portfolio_intel.analytics.risk import (
    DEFAULT_RISK_FREE_RATE,
    RiskSummary,
    summarize_risk,
)
from portfolio_intel.analytics.valuation import (
    HoldingValue,
    PricePoint,
    holding_weights,
    total_cost_basis_inr,
    total_market_value_inr,
    value_holdings,
)
from portfolio_intel.market_data.corporate_actions import CorporateAction
from portfolio_intel.market_data.indices import select_index_closes
from portfolio_intel.market_data.nav import NavHistory, to_nav_series
from portfolio_intel.market_data.price_history import (
    adjust_for_corporate_actions,
    to_close_rupees,
)
from portfolio_intel.money import paise_to_rupees
from portfolio_intel.portfolio import AssetType, Lot

BENCHMARK_NAMES = ("Nifty 50", "Nifty 500")
# Carry a price across short gaps (a fund NAV on a stock-market holiday, a brief
# suspension). Longer gaps stay missing and are reported as errors.
FORWARD_FILL_LIMIT_DAYS = 5


@dataclass(frozen=True)
class PortfolioMarketData:
    """Everything a portfolio needs from the market, up to the valuation date.

    Attributes:
        prices: Split-adjusted closes and NAVs (float64), one column per
            identifier, on the benchmark's trading days.
        latest_prices: Exact latest raw close or NAV per identifier.
        benchmark_closes: Closing levels of each benchmark index.
    """

    prices: pd.DataFrame
    latest_prices: dict[str, PricePoint]
    benchmark_closes: pd.DataFrame


@dataclass(frozen=True)
class PortfolioPerformance:
    """Valuation, returns, risk and benchmark comparison for one portfolio.

    ``growth_history`` is the value of one rupee in the portfolio and in each
    benchmark on every trading day since the first purchase.
    """

    as_of: date
    holdings: list[HoldingValue]
    market_value_inr: Decimal
    cost_basis_inr: Decimal
    weights: dict[str, float]
    first_purchase: date
    time_weighted_cagr: float
    xirr: float
    risk: RiskSummary
    benchmarks: list[BenchmarkComparison]
    primary_benchmark: str
    growth_history: pd.DataFrame

    @property
    def unrealized_gain_inr(self) -> Decimal:
        return self.market_value_inr - self.cost_basis_inr


def latest_equity_prices(
    price_table: pd.DataFrame, symbols: Sequence[str], *, as_of: date
) -> dict[str, PricePoint]:
    """Exact raw closing price of each stock on its last trading day by ``as_of``.

    Raw (unadjusted) closes are correct here because quantities are as held
    today, after every past split and bonus.
    """
    on_or_before = price_table[
        price_table["symbol"].isin(symbols) & (price_table["trade_date"] <= as_of)
    ]
    latest_rows = on_or_before.sort_values("trade_date").groupby("symbol").tail(1)
    return {
        str(symbol): PricePoint(trade_date, paise_to_rupees(int(close_paise)))
        for symbol, trade_date, close_paise in zip(
            latest_rows["symbol"],
            latest_rows["trade_date"],
            latest_rows["close_paise"],
            strict=True,
        )
    }


def latest_nav(history: NavHistory, *, as_of: date) -> PricePoint | None:
    """The exact NAV on the last day on or before ``as_of``; None if none exists."""
    eligible_dates = [nav_date for nav_date in history.navs if nav_date <= as_of]
    if not eligible_dates:
        return None
    last_date = max(eligible_dates)
    return PricePoint(last_date, history.navs[last_date])


def build_market_data(
    lots: Sequence[Lot],
    *,
    price_table: pd.DataFrame,
    index_table: pd.DataFrame,
    corporate_actions: Sequence[CorporateAction],
    nav_histories: Mapping[str, NavHistory],
    as_of: date,
) -> PortfolioMarketData:
    """Collect prices, NAVs and benchmark levels for the identifiers in ``lots``."""
    symbols = sorted(
        {lot.identifier for lot in lots if lot.asset_type is AssetType.EQUITY}
    )
    scheme_codes = sorted(
        {lot.identifier for lot in lots if lot.asset_type is AssetType.MUTUAL_FUND}
    )

    # The benchmark's trading days are the calendar every series is aligned to.
    benchmark_closes = select_index_closes(index_table, list(BENCHMARK_NAMES))
    benchmark_closes = benchmark_closes[benchmark_closes.index <= as_of]
    calendar = benchmark_closes.index

    columns: dict[str, pd.Series] = {}
    if symbols:
        adjusted = adjust_for_corporate_actions(
            to_close_rupees(price_table, symbols), corporate_actions
        )
        for symbol in symbols:
            columns[symbol] = adjusted[symbol]
    for scheme_code in scheme_codes:
        columns[scheme_code] = to_nav_series(nav_histories[scheme_code])
    prices = pd.DataFrame(
        {
            identifier: series.reindex(series.index.union(calendar))
            .ffill(limit=FORWARD_FILL_LIMIT_DAYS)
            .reindex(calendar)
            for identifier, series in columns.items()
        },
        index=calendar,
    )

    latest_prices = latest_equity_prices(price_table, symbols, as_of=as_of)
    for scheme_code in scheme_codes:
        nav_point = latest_nav(nav_histories[scheme_code], as_of=as_of)
        if nav_point is not None:
            latest_prices[scheme_code] = nav_point

    return PortfolioMarketData(prices, latest_prices, benchmark_closes)


def analyze_performance(
    lots: Sequence[Lot],
    market_data: PortfolioMarketData,
    *,
    as_of: date,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> PortfolioPerformance:
    """Value the portfolio and measure its returns, risk and benchmark fit."""
    holdings = value_holdings(lots, market_data.latest_prices)
    market_value = total_market_value_inr(holdings)

    # Returns come from the time-weighted history, so purchases are not gains.
    values = portfolio_value_history(lots, market_data.prices)
    flows = purchase_cash_flows(lots, values.index)
    daily_returns = time_weighted_returns(values, flows)
    growth = growth_index(daily_returns, start=values.index[0])

    comparisons = [
        compare_with_benchmark(
            daily_returns,
            market_data.benchmark_closes[name].pct_change(),
            benchmark_name=name,
            risk_free_rate=risk_free_rate,
        )
        for name in BENCHMARK_NAMES
    ]

    return PortfolioPerformance(
        as_of=as_of,
        holdings=holdings,
        market_value_inr=market_value,
        cost_basis_inr=total_cost_basis_inr(holdings),
        weights=holding_weights(holdings),
        first_purchase=min(lot.purchase_date for lot in lots),
        time_weighted_cagr=compound_annual_growth_rate(growth),
        xirr=xirr(
            investor_cash_flows(lots, current_value_inr=market_value, as_of=as_of)
        ),
        risk=summarize_risk(daily_returns, growth, risk_free_rate=risk_free_rate),
        benchmarks=comparisons,
        primary_benchmark=primary_benchmark(comparisons).benchmark_name,
        growth_history=growth_comparison(growth, market_data.benchmark_closes),
    )
