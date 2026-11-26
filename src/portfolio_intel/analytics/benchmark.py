"""How a portfolio behaved relative to a market index.

All inputs are daily simple returns over the same trading days. The risk-free
rate is an annual rate, converted to a daily rate for excess returns.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_intel.analysis.returns import TRADING_DAYS_PER_YEAR

MINIMUM_OVERLAP_DAYS = 60


@dataclass(frozen=True)
class BenchmarkComparison:
    """Relative-performance measures against one benchmark.

    Attributes:
        beta: Portfolio move per 1% benchmark move.
        alpha: Annual return beyond what beta explains (Jensen's alpha).
        r_squared: Share of portfolio variance the benchmark explains.
        tracking_error: Annualized volatility of the return difference.
        information_ratio: Annual excess return per unit of tracking error.
        up_capture: Average portfolio return on benchmark up days, relative
            to the benchmark's.
        down_capture: The same on benchmark down days; below 1 means smaller
            losses than the benchmark.
    """

    benchmark_name: str
    trading_days: int
    beta: float
    alpha: float
    r_squared: float
    tracking_error: float
    information_ratio: float
    up_capture: float
    down_capture: float


def compare_with_benchmark(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    benchmark_name: str,
    risk_free_rate: float,
) -> BenchmarkComparison:
    """Compare daily returns on the trading days both series have.

    Raises:
        ValueError: Fewer than 60 common trading days.
    """
    aligned = pd.concat(
        {"portfolio": portfolio_returns, "benchmark": benchmark_returns}, axis=1
    ).dropna()
    if len(aligned) < MINIMUM_OVERLAP_DAYS:
        raise ValueError(
            f"Only {len(aligned)} common days with {benchmark_name}; "
            f"need {MINIMUM_OVERLAP_DAYS}"
        )
    portfolio = aligned["portfolio"]
    benchmark = aligned["benchmark"]
    daily_risk_free = risk_free_rate / TRADING_DAYS_PER_YEAR

    # Beta is the regression slope of portfolio on benchmark returns.
    benchmark_variance = float(benchmark.var())
    beta = float(portfolio.cov(benchmark)) / benchmark_variance
    correlation = float(portfolio.corr(benchmark))

    excess_portfolio = float(portfolio.mean()) - daily_risk_free
    excess_benchmark = float(benchmark.mean()) - daily_risk_free
    alpha = (excess_portfolio - beta * excess_benchmark) * TRADING_DAYS_PER_YEAR

    difference = portfolio - benchmark
    tracking_error = float(difference.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)
    information_ratio = (
        float(difference.mean()) * TRADING_DAYS_PER_YEAR / tracking_error
    )

    # Capture ratios compare average returns on the benchmark's up and down days.
    up_days = benchmark > 0
    down_days = benchmark < 0
    up_capture = float(portfolio[up_days].mean() / benchmark[up_days].mean())
    down_capture = float(portfolio[down_days].mean() / benchmark[down_days].mean())

    return BenchmarkComparison(
        benchmark_name=benchmark_name,
        trading_days=len(aligned),
        beta=beta,
        alpha=alpha,
        r_squared=correlation**2,
        tracking_error=float(tracking_error),
        information_ratio=float(information_ratio),
        up_capture=up_capture,
        down_capture=down_capture,
    )


def primary_benchmark(comparisons: list[BenchmarkComparison]) -> BenchmarkComparison:
    """The benchmark that explains most of the portfolio's movement (highest R²).

    Raises:
        ValueError: No comparisons were given.
    """
    if not comparisons:
        raise ValueError("At least one benchmark comparison is needed")
    return max(comparisons, key=lambda comparison: comparison.r_squared)
