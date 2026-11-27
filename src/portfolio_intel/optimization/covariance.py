"""Next-month covariance of the holdings: forecast volatilities, shrunk correlations.

Covariance = D C D, where D holds each holding's HAR volatility forecast
(Part 4) and C is the last year's correlation of daily returns. A sample
correlation of 30 holdings from 252 days is noisy, and optimizers chase the
noise (they pile into pairs that happened to look uncorrelated). Ledoit-Wolf
shrinkage pulls the estimate towards "all correlations equal zero" by an
amount it estimates from the data itself.

sklearn ships without type information, so its import carries a narrow,
named suppression (AGENTS.md section 11.2).
"""

from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf  # pyright: ignore[reportMissingTypeStubs]

from portfolio_intel.analysis.returns import log_returns
from portfolio_intel.forecasting.portfolio_forecast import (
    CORRELATION_LOOKBACK_DAYS,
    MINIMUM_CORRELATION_DAYS,
    InsufficientHistoryError,
)


def shrunk_correlation(
    prices: pd.DataFrame,
    *,
    as_of: date,
    lookback_days: int = CORRELATION_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Ledoit-Wolf-shrunk correlation of daily log returns over the last year.

    Uses only days on which every holding has a return.

    Raises:
        InsufficientHistoryError: Fewer than 60 common days by ``as_of``.
    """
    recent = prices[prices.index <= as_of].tail(lookback_days + 1)
    returns = pd.DataFrame(
        {column: log_returns(recent[column]) for column in recent.columns}
    ).dropna()
    if len(returns) < MINIMUM_CORRELATION_DAYS:
        raise InsufficientHistoryError(
            f"Only {len(returns)} common return days by {as_of}; "
            f"need {MINIMUM_CORRELATION_DAYS}"
        )

    # Standardize first, so shrinkage acts on correlations rather than variances.
    values = returns.to_numpy(dtype=np.float64)
    standardized = (values - values.mean(axis=0)) / values.std(axis=0)
    estimator = LedoitWolf().fit(standardized)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    shrunk: NDArray[np.float64] = np.asarray(
        estimator.covariance_,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        dtype=np.float64,
    )

    # Rescale so the diagonal is exactly 1.
    scale = np.sqrt(np.diag(shrunk))
    correlation = shrunk / np.outer(scale, scale)
    return pd.DataFrame(correlation, index=returns.columns, columns=returns.columns)


def forecast_covariance(
    volatilities: Mapping[str, float], correlation: pd.DataFrame
) -> pd.DataFrame:
    """Annualized covariance D C D in the order of ``volatilities``."""
    identifiers = list(volatilities)
    sigma = np.array([volatilities[i] for i in identifiers], dtype=np.float64)
    matrix = correlation.loc[identifiers, identifiers].to_numpy(dtype=np.float64)
    covariance = np.outer(sigma, sigma) * matrix
    return pd.DataFrame(covariance, index=identifiers, columns=identifiers)
