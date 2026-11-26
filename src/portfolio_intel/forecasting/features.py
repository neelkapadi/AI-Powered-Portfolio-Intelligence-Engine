"""Volatility measures used as forecast inputs and as the forecast target.

Every function here uses only data up to and including day t for the value on
day t, except ``forward_realized_volatility``, which is the target and looks
only after day t. Volatilities are annualized; realized volatility is the root
mean square of daily log returns (zero mean), the usual definition for
forecasting because daily mean returns are tiny and noisy.
"""

import math

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import TRADING_DAYS_PER_YEAR

ANNUALIZATION = math.sqrt(TRADING_DAYS_PER_YEAR)
RISKMETRICS_DECAY = 0.94


def log_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise ln(numerator / denominator), keeping the Series index."""
    ratio = (numerator / denominator).to_numpy(dtype=np.float64)
    return pd.Series(np.log(ratio), index=numerator.index)


def realized_volatility(log_returns: pd.Series, *, window_days: int) -> pd.Series:
    """Annualized root mean square of the last ``window_days`` returns, ending on t."""
    return (log_returns**2).rolling(window_days).mean().pow(0.5) * ANNUALIZATION


def forward_realized_volatility(
    log_returns: pd.Series, *, horizon_days: int
) -> pd.Series:
    """Target: annualized realized volatility over days t+1 to t+horizon.

    The last ``horizon_days`` dates have no complete future window and are NaN.
    """
    next_day_squares = (log_returns**2).shift(-1)
    window_mean = (
        next_day_squares.rolling(horizon_days).mean().shift(-(horizon_days - 1))
    )
    return window_mean.pow(0.5) * ANNUALIZATION


def ewma_volatility(
    log_returns: pd.Series, *, decay: float = RISKMETRICS_DECAY
) -> pd.Series:
    """RiskMetrics volatility: variance_t = decay * variance_(t-1) + (1 - decay) * r_t²."""
    variance = (log_returns**2).ewm(alpha=1 - decay, adjust=False).mean()
    return variance.pow(0.5) * ANNUALIZATION


def parkinson_volatility(
    high: pd.Series, low: pd.Series, *, window_days: int
) -> pd.Series:
    """Range-based volatility from daily highs and lows (Parkinson, 1980).

    Uses ln(high / low) within each day, which splits and bonuses do not change,
    so raw exchange prices can be used directly.
    """
    squared_range = log_ratio(high, low) ** 2
    daily_variance = squared_range.rolling(window_days).mean() / (4 * math.log(2))
    return daily_variance.pow(0.5) * ANNUALIZATION


def garman_klass_volatility(
    open_price: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    window_days: int,
) -> pd.Series:
    """Range-based volatility using open, high, low and close (Garman-Klass, 1980)."""
    range_term = 0.5 * log_ratio(high, low) ** 2
    drift_term = (2 * math.log(2) - 1) * log_ratio(close, open_price) ** 2
    daily_variance = (range_term - drift_term).rolling(window_days).mean()
    return daily_variance.clip(lower=0).pow(0.5) * ANNUALIZATION


def largest_recent_move(log_returns: pd.Series, *, window_days: int) -> pd.Series:
    """Largest absolute daily return over the last ``window_days`` days."""
    return log_returns.abs().rolling(window_days).max()
