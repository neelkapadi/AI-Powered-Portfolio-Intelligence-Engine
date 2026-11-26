"""Each holding's share of total portfolio risk.

Portfolio variance is wᵀΣw. Holding i contributes w_i · (Σw)_i to it, and the
contributions add up to the whole variance. A holding's share of risk can be
far larger than its share of money when it is volatile or moves with the rest.
"""

from collections.abc import Mapping

import pandas as pd

# About three years of trading days: long enough to estimate covariances, recent
# enough to reflect how holdings behave now.
DEFAULT_LOOKBACK_DAYS = 756
MINIMUM_OBSERVATIONS = 60


def risk_contributions(
    weights: Mapping[str, float],
    daily_returns: pd.DataFrame,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> dict[str, float]:
    """Fraction of portfolio variance contributed by each holding; sums to 1.

    Uses the most recent ``lookback_days`` days on which every holding has a
    return.

    Raises:
        ValueError: A holding has no returns, or fewer than 60 common days exist.
    """
    identifiers = list(weights)
    missing = sorted(set(identifiers) - set(daily_returns.columns))
    if missing:
        raise ValueError(f"No returns for: {missing}")

    recent = daily_returns[identifiers].dropna().tail(lookback_days)
    if len(recent) < MINIMUM_OBSERVATIONS:
        raise ValueError(
            f"Only {len(recent)} common return days; need {MINIMUM_OBSERVATIONS}"
        )

    weight_vector = pd.Series(weights, dtype="float64")[identifiers]
    covariance = recent.cov()
    marginal = covariance.dot(weight_vector)
    contributions = weight_vector * marginal
    portfolio_variance = float(contributions.sum())
    return {
        identifier: float(contributions[identifier]) / portfolio_variance
        for identifier in identifiers
    }
