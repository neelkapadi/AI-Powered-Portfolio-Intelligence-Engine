"""Returns, volatility and drawdowns of a single price series.

Prices are adjusted closes (or NAVs, or index levels) indexed by trading date.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class DrawdownEpisode:
    """One fall from a peak to a trough, and the day the peak was regained.

    ``recovery_date`` is None when the price has not yet returned to the peak.
    """

    peak_date: date
    trough_date: date
    recovery_date: date | None
    depth: float


def log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns, ln(P_t / P_{t-1}), between consecutive available prices."""
    available = prices.dropna()
    log_prices = pd.Series(np.log(available.to_numpy()), index=available.index)
    return log_prices.diff().dropna()


def compound_annual_growth_rate(prices: pd.Series) -> float:
    """Growth per calendar year between the first and last available price.

    Raises:
        ValueError: Fewer than two prices, or they fall on the same day.
    """
    available = prices.dropna()
    if len(available) < 2:
        raise ValueError("At least two prices are needed for a growth rate")
    first_date, last_date = available.index[0], available.index[-1]
    years = (last_date - first_date).days / DAYS_PER_YEAR
    if years <= 0:
        raise ValueError("Prices must span more than one day")
    growth = float(available.iloc[-1] / available.iloc[0])
    return growth ** (1 / years) - 1


def annualized_volatility(returns: pd.Series) -> float:
    """Standard deviation of daily returns scaled to one year."""
    return float(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def rolling_volatility(returns: pd.Series, *, window_days: int) -> pd.Series:
    """Annualized volatility over a trailing window of trading days."""
    rolling_std = returns.rolling(window_days).std()
    return (rolling_std * np.sqrt(TRADING_DAYS_PER_YEAR)).dropna()


def drawdowns(prices: pd.Series) -> pd.Series:
    """Fractional distance below the running peak; 0 at a new high, negative below."""
    available = prices.dropna()
    return available / available.cummax() - 1


def largest_drawdowns(prices: pd.Series, *, count: int) -> list[DrawdownEpisode]:
    """The deepest separate drawdown episodes, deepest first.

    An episode starts at a running peak and ends when that peak is regained, so
    episodes never overlap.
    """
    underwater = drawdowns(prices)
    episodes: list[DrawdownEpisode] = []

    peak_date: date | None = None
    trough_date: date | None = None
    depth = 0.0
    for trade_date, level in zip(underwater.index, underwater.to_numpy(), strict=True):
        if level == 0:
            # A new high closes any open episode and becomes the next peak.
            if peak_date is not None and trough_date is not None:
                episodes.append(
                    DrawdownEpisode(peak_date, trough_date, trade_date, depth)
                )
            peak_date, trough_date, depth = trade_date, None, 0.0
        elif level < depth:
            trough_date, depth = trade_date, float(level)

    # An episode still under water at the end has no recovery date yet.
    if peak_date is not None and trough_date is not None:
        episodes.append(DrawdownEpisode(peak_date, trough_date, None, depth))

    episodes.sort(key=lambda episode: episode.depth)
    return episodes[:count]
