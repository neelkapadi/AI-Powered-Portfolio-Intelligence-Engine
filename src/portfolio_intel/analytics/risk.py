"""Risk measures for a portfolio's daily returns and value history.

Part 2 found fat tails (excess kurtosis about 21), so value at risk is read
from the actual return history rather than a normal-distribution formula, and
expected shortfall (CVaR) is reported alongside it.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import (
    TRADING_DAYS_PER_YEAR,
    annualized_volatility,
    largest_drawdowns,
)

# Approximate average 91-day Treasury bill yield, 2019-2026. Stated in every
# report and adjustable by the caller.
DEFAULT_RISK_FREE_RATE = 0.06
VALUE_AT_RISK_CONFIDENCE = 0.95


@dataclass(frozen=True)
class RiskSummary:
    """Risk of a portfolio over its whole history.

    Value at risk and expected shortfall are one-day losses, as positive
    fractions of portfolio value: a VaR of 0.02 means a 2% loss. A portfolio
    that never fell below a previous peak has a drawdown of 0 and no dates.
    """

    annualized_volatility: float
    max_drawdown: float
    max_drawdown_peak: date | None
    max_drawdown_trough: date | None
    max_drawdown_recovery: date | None
    sharpe_ratio: float
    sortino_ratio: float | None
    value_at_risk_95: float
    expected_shortfall_95: float
    risk_free_rate: float


def sharpe_ratio(daily_returns: pd.Series, *, risk_free_rate: float) -> float:
    """Annualized excess return per unit of total volatility."""
    excess = daily_returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def sortino_ratio(daily_returns: pd.Series, *, risk_free_rate: float) -> float | None:
    """Annualized excess return per unit of downside deviation.

    Only returns below the risk-free rate count as risk. Returns None when no
    day fell short of the risk-free rate, because the ratio is then undefined.
    """
    excess = daily_returns - risk_free_rate / TRADING_DAYS_PER_YEAR
    downside_deviation = float(np.sqrt((excess.clip(upper=0) ** 2).mean()))
    if downside_deviation == 0:
        return None
    return float(excess.mean() / downside_deviation * np.sqrt(TRADING_DAYS_PER_YEAR))


def historical_value_at_risk(
    daily_returns: pd.Series, *, confidence: float = VALUE_AT_RISK_CONFIDENCE
) -> tuple[float, float]:
    """One-day value at risk and expected shortfall from the return history.

    Returns:
        The loss exceeded on only ``1 - confidence`` of days, and the average
        loss on those worst days, both as positive fractions.
    """
    cutoff = float(daily_returns.quantile(1 - confidence))
    worst_days = daily_returns[daily_returns <= cutoff]
    return -cutoff, -float(worst_days.mean())


def summarize_risk(
    daily_returns: pd.Series,
    growth: pd.Series,
    *,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> RiskSummary:
    """All risk measures for one portfolio.

    ``growth`` is the time-weighted growth index, so drawdowns are not
    distorted by money added during the period.

    Raises:
        ValueError: Fewer than two returns.
    """
    if len(daily_returns) < 2:
        raise ValueError("Risk measures need at least two daily returns")
    episodes = largest_drawdowns(growth, count=1)
    deepest = episodes[0] if episodes else None
    value_at_risk, expected_shortfall = historical_value_at_risk(daily_returns)

    return RiskSummary(
        annualized_volatility=annualized_volatility(daily_returns),
        max_drawdown=deepest.depth if deepest else 0.0,
        max_drawdown_peak=deepest.peak_date if deepest else None,
        max_drawdown_trough=deepest.trough_date if deepest else None,
        max_drawdown_recovery=deepest.recovery_date if deepest else None,
        sharpe_ratio=sharpe_ratio(daily_returns, risk_free_rate=risk_free_rate),
        sortino_ratio=sortino_ratio(daily_returns, risk_free_rate=risk_free_rate),
        value_at_risk_95=value_at_risk,
        expected_shortfall_95=expected_shortfall,
        risk_free_rate=risk_free_rate,
    )
