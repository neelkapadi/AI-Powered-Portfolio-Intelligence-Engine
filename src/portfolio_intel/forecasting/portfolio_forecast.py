"""Forecast next month's volatility for each holding and for the whole portfolio.

Part 4b chose HAR as the production model. HAR needs only past returns (5, 21
and 63-day realized volatility), so the same method covers stocks (adjusted
closes) and mutual funds (NAVs, which have no daily high or low).

Stocks and funds get separate HAR fits: HAR pulls forecasts towards the
long-run volatility of the data it was trained on, and diversified funds are
far calmer than single stocks.

The portfolio forecast combines holding forecasts with the last year's
correlations: sigma_p = sqrt(v' C v), where v_i = weight_i x forecast_i.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import TRADING_DAYS_PER_YEAR, log_returns
from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.dataset import HORIZON_DAYS, TARGET_COLUMN
from portfolio_intel.forecasting.evaluation import walk_forward_folds
from portfolio_intel.forecasting.features import (
    forward_realized_volatility,
    realized_volatility,
)
from portfolio_intel.portfolio import Lot

RETURN_FEATURES = ("rv_5", "rv_21", "rv_63")
CORRELATION_LOOKBACK_DAYS = 252
MINIMUM_CORRELATION_DAYS = 60


class InsufficientHistoryError(LookupError):
    """A holding lacks the return history a forecast needs."""


@dataclass
class HoldingVolatilityModels:
    """HAR fitted separately on stock returns and on fund NAV returns."""

    stocks: HarModel
    funds: HarModel


@dataclass(frozen=True)
class VolatilityForecast:
    """Forecast annualized volatility over the next ``horizon_days`` trading days."""

    as_of: date
    horizon_days: int
    portfolio_volatility: float
    holding_volatility: dict[str, float]


def return_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Long table of return-only features and the 21-day-ahead target.

    ``prices`` has one column per identifier (adjusted closes or NAVs) by date.
    Rows lacking a feature are dropped; recent rows keep a NaN target.
    """
    frames: list[pd.DataFrame] = []
    for identifier in prices.columns:
        returns = log_returns(prices[identifier])
        frame = pd.DataFrame(
            {
                "log_return": returns,
                "rv_5": realized_volatility(returns, window_days=5),
                "rv_21": realized_volatility(returns, window_days=21),
                "rv_63": realized_volatility(returns, window_days=63),
                TARGET_COLUMN: forward_realized_volatility(
                    returns, horizon_days=HORIZON_DAYS
                ),
            }
        )
        frame.insert(0, "symbol", str(identifier))
        frames.append(frame)
    panel = pd.concat(frames)
    panel.index.name = "trade_date"
    return panel.reset_index().dropna(subset=list(RETURN_FEATURES))


def fit_holding_models(
    stock_prices: pd.DataFrame,
    fund_prices: pd.DataFrame,
    *,
    train_end: date | None = None,
) -> HoldingVolatilityModels:
    """Fit HAR on stock and fund return histories up to ``train_end`` (all if None)."""
    models = HoldingVolatilityModels(stocks=HarModel(), funds=HarModel())
    for model, prices in ((models.stocks, stock_prices), (models.funds, fund_prices)):
        panel = return_panel(prices)
        if train_end is not None:
            panel = panel[panel["trade_date"] <= train_end]
        model.fit(panel)
    return models


def forecast_holding_volatility(
    models: HoldingVolatilityModels,
    prices: pd.DataFrame,
    *,
    fund_codes: Collection[str],
    as_of: date,
) -> dict[str, float]:
    """HAR forecast for every column of ``prices``, using data up to ``as_of``.

    Raises:
        InsufficientHistoryError: A holding has under 64 days of history by ``as_of``.
    """
    history = prices[prices.index <= as_of]
    latest = return_panel(history).groupby("symbol").tail(1).set_index("symbol")
    missing = sorted(set(map(str, prices.columns)) - set(latest.index))
    if missing:
        raise InsufficientHistoryError(f"Not enough history by {as_of} for: {missing}")

    forecasts: dict[str, float] = {}
    for identifier, features in latest.iterrows():
        model = models.funds if identifier in fund_codes else models.stocks
        row = features.to_frame().T
        forecasts[str(identifier)] = float(model.predict(row, row).iloc[0])
    return forecasts


def trailing_correlation(
    prices: pd.DataFrame,
    *,
    as_of: date,
    lookback_days: int = CORRELATION_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Correlation of daily log returns over the last ``lookback_days`` days.

    Raises:
        InsufficientHistoryError: Some pair has fewer than 60 common days.
    """
    recent = prices[prices.index <= as_of].tail(lookback_days + 1)
    returns = pd.DataFrame(
        {column: log_returns(recent[column]) for column in recent.columns}
    )
    correlation = returns.corr(min_periods=MINIMUM_CORRELATION_DAYS)
    if correlation.isna().to_numpy().any():
        raise InsufficientHistoryError(f"Too little common history by {as_of}")
    return correlation


def portfolio_volatility(
    weights: Mapping[str, float],
    holding_volatility: Mapping[str, float],
    correlation: pd.DataFrame,
) -> float:
    """Volatility of the weighted holdings: sqrt(v' C v), v_i = w_i x sigma_i."""
    identifiers = list(weights)
    scaled = np.array([weights[i] * holding_volatility[i] for i in identifiers])
    matrix = correlation.loc[identifiers, identifiers].to_numpy(dtype=np.float64)
    return math.sqrt(float(scaled @ matrix @ scaled))


def forecast_portfolio(
    models: HoldingVolatilityModels,
    weights: Mapping[str, float],
    prices: pd.DataFrame,
    *,
    fund_codes: Collection[str],
    as_of: date,
) -> VolatilityForecast:
    """Next-month volatility forecast for each holding and the weighted portfolio."""
    held = prices[list(weights)]
    holdings = forecast_holding_volatility(
        models, held, fund_codes=fund_codes, as_of=as_of
    )
    correlation = trailing_correlation(held, as_of=as_of)
    return VolatilityForecast(
        as_of=as_of,
        horizon_days=HORIZON_DAYS,
        portfolio_volatility=portfolio_volatility(weights, holdings, correlation),
        holding_volatility=holdings,
    )


def fixed_weight_volatility(
    prices: pd.DataFrame, weights: Mapping[str, float], *, start: date, end: date
) -> float:
    """Realized volatility of a portfolio held at fixed weights between two dates.

    Uses daily simple returns weighted and summed, then the annualized root
    mean square of the portfolio's log returns over days after ``start`` up to
    and including ``end``.
    """
    window = prices[(prices.index >= start) & (prices.index <= end)][list(weights)]
    daily = window.pct_change().iloc[1:]
    portfolio = daily.to_numpy(dtype=np.float64) @ np.array(list(weights.values()))
    log_portfolio = np.log1p(portfolio)
    return math.sqrt(float(np.mean(log_portfolio**2)) * TRADING_DAYS_PER_YEAR)


def weights_on_day(
    lots: Sequence[Lot], prices: pd.DataFrame, *, position: int
) -> dict[str, float] | None:
    """Value weights of the lots already bought by row ``position`` of ``prices``.

    Returns None when nothing had been bought yet. Statistical weights only:
    quantities and prices are converted to float here.
    """
    as_of = prices.index[position]
    held = [lot for lot in lots if lot.purchase_date <= as_of]
    if not held:
        return None
    closing = prices.iloc[position].to_numpy(dtype=np.float64)
    price_today = dict(zip(map(str, prices.columns), closing, strict=True))
    values: dict[str, float] = {}
    for lot in held:
        value = float(lot.quantity) * float(price_today[lot.identifier])
        values[lot.identifier] = values.get(lot.identifier, 0.0) + value
    total = sum(values.values())
    return {identifier: value / total for identifier, value in values.items()}


def backtest_portfolio_forecast(
    lots: Sequence[Lot],
    prices: pd.DataFrame,
    *,
    training_stock_prices: pd.DataFrame,
    training_fund_prices: pd.DataFrame,
    fund_codes: Collection[str],
    first_test_year: int,
    step_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Walk-forward check of the portfolio forecast against what followed.

    Every ``step_days`` trading days from ``first_test_year``, the holdings
    already bought are weighted by their value that day, HAR (fitted on data
    ending 21 trading days before the test year) forecasts the next 21 days,
    and the forecast is compared with the realized volatility of those
    weights. The naive forecast is the same weights' volatility over the
    previous 21 days.

    Returns:
        One row per forecast date: forecast, naive and realized volatility.
    """
    calendar = list(prices.index)
    rows: list[dict[str, object]] = []
    for fold in walk_forward_folds(calendar, first_test_year=first_test_year):
        models = fit_holding_models(
            training_stock_prices, training_fund_prices, train_end=fold.train_end
        )
        start = calendar.index(fold.test_start)
        end = calendar.index(fold.test_end)
        for position in range(start, end + 1, step_days):
            # Each forecast needs a complete 21-day window after it.
            if position + HORIZON_DAYS >= len(calendar):
                break
            as_of = calendar[position]
            weights = weights_on_day(lots, prices, position=position)
            if weights is None:
                continue

            forecast = forecast_portfolio(
                models, weights, prices, fund_codes=fund_codes, as_of=as_of
            )
            rows.append(
                {
                    "as_of": as_of,
                    "forecast": forecast.portfolio_volatility,
                    "naive": fixed_weight_volatility(
                        prices,
                        weights,
                        start=calendar[position - HORIZON_DAYS],
                        end=as_of,
                    ),
                    "realized": fixed_weight_volatility(
                        prices,
                        weights,
                        start=as_of,
                        end=calendar[position + HORIZON_DAYS],
                    ),
                }
            )
    return pd.DataFrame(rows)
