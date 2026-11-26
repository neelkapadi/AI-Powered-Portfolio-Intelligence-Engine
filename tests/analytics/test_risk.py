import math
from datetime import date

import pandas as pd
import pytest

from portfolio_intel.analytics.risk import (
    historical_value_at_risk,
    sharpe_ratio,
    sortino_ratio,
    summarize_risk,
)


def test_value_at_risk_and_shortfall_come_from_the_worst_days() -> None:
    # Twenty days: the single worst is -5%, so 95% VaR is the 5th percentile.
    returns = pd.Series([-0.05] + [0.01] * 19)
    expected_cutoff = returns.quantile(0.05)

    value_at_risk, expected_shortfall = historical_value_at_risk(returns)

    assert value_at_risk == pytest.approx(-expected_cutoff)
    assert expected_shortfall == pytest.approx(0.05)


def test_sharpe_ratio_uses_excess_return_over_volatility() -> None:
    returns = pd.Series([0.01, -0.01, 0.02, 0.0])
    daily_mean, daily_std = returns.mean(), returns.std()

    ratio = sharpe_ratio(returns, risk_free_rate=0.0)

    assert ratio == pytest.approx(daily_mean / daily_std * math.sqrt(252))


def test_sortino_counts_only_downside_moves() -> None:
    returns = pd.Series([0.02, -0.01, 0.02, -0.01])
    # Downside deviation: sqrt(mean([0, 0.0001, 0, 0.0001])) = sqrt(0.00005).
    expected = returns.mean() / math.sqrt(0.00005) * math.sqrt(252)

    ratio = sortino_ratio(returns, risk_free_rate=0.0)

    assert ratio == pytest.approx(expected)


def test_sortino_is_undefined_without_downside_days() -> None:
    returns = pd.Series([0.01, 0.02, 0.01])

    ratio = sortino_ratio(returns, risk_free_rate=0.0)

    assert ratio is None


def test_risk_summary_reports_the_deepest_drawdown() -> None:
    trade_dates = [date(2024, 1, day) for day in range(1, 6)]
    growth = pd.Series([1.0, 1.2, 0.9, 1.3, 1.25], index=trade_dates)
    returns = growth.pct_change().dropna()

    summary = summarize_risk(returns, growth, risk_free_rate=0.06)

    assert summary.max_drawdown == pytest.approx(-0.25)
    assert summary.max_drawdown_peak == date(2024, 1, 2)
    assert summary.max_drawdown_trough == date(2024, 1, 3)
    assert summary.max_drawdown_recovery == date(2024, 1, 4)
    assert summary.risk_free_rate == 0.06


def test_portfolio_that_never_fell_has_zero_drawdown() -> None:
    trade_dates = [date(2024, 1, day) for day in range(1, 4)]
    growth = pd.Series([1.0, 1.1, 1.2], index=trade_dates)

    summary = summarize_risk(growth.pct_change().dropna(), growth)

    assert summary.max_drawdown == 0.0
    assert summary.max_drawdown_peak is None
    assert summary.sortino_ratio is None


def test_fewer_than_two_returns_raise() -> None:
    growth = pd.Series([1.0, 1.1], index=[date(2024, 1, 1), date(2024, 1, 2)])

    with pytest.raises(ValueError, match="at least two"):
        summarize_risk(growth.pct_change().dropna(), growth)
