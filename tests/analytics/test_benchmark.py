import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analytics.benchmark import (
    BenchmarkComparison,
    compare_with_benchmark,
    primary_benchmark,
)


def make_benchmark_returns() -> pd.Series:
    rng = np.random.default_rng(11)
    return pd.Series(rng.normal(0.0005, 0.01, 500))


def test_portfolio_moving_twice_the_benchmark_has_beta_two() -> None:
    benchmark = make_benchmark_returns()

    comparison = compare_with_benchmark(
        2 * benchmark, benchmark, benchmark_name="Index", risk_free_rate=0.0
    )

    assert comparison.beta == pytest.approx(2.0)
    assert comparison.r_squared == pytest.approx(1.0)
    assert comparison.alpha == pytest.approx(0.0, abs=1e-12)
    assert comparison.up_capture == pytest.approx(2.0)
    assert comparison.down_capture == pytest.approx(2.0)


def test_constant_extra_return_shows_as_alpha_with_beta_one() -> None:
    benchmark = make_benchmark_returns()
    daily_edge = 0.0001

    comparison = compare_with_benchmark(
        benchmark + daily_edge, benchmark, benchmark_name="Index", risk_free_rate=0.0
    )

    assert comparison.beta == pytest.approx(1.0)
    assert comparison.alpha == pytest.approx(daily_edge * 252)
    assert comparison.tracking_error == pytest.approx(0.0, abs=1e-12)


def test_too_little_overlap_raises() -> None:
    short = pd.Series([0.01] * 30)

    with pytest.raises(ValueError, match="need 60"):
        compare_with_benchmark(
            short, short, benchmark_name="Index", risk_free_rate=0.06
        )


def make_comparison(name: str, r_squared: float) -> BenchmarkComparison:
    return BenchmarkComparison(name, 500, 1.0, 0.0, r_squared, 0.05, 0.0, 1.0, 1.0)


def test_primary_benchmark_is_the_one_with_highest_r_squared() -> None:
    comparisons = [
        make_comparison("Nifty 50", 0.40),
        make_comparison("Nifty 500", 0.54),
    ]

    primary = primary_benchmark(comparisons)

    assert primary.benchmark_name == "Nifty 500"
