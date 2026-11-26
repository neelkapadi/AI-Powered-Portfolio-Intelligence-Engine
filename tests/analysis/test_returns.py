import math
from datetime import date

import pandas as pd
import pytest

from portfolio_intel.analysis.returns import (
    annualized_volatility,
    compound_annual_growth_rate,
    drawdowns,
    largest_drawdowns,
    log_returns,
    rolling_volatility,
)


def make_prices(values: list[float]) -> pd.Series:
    trade_dates = [date(2024, 1, day) for day in range(1, len(values) + 1)]
    return pd.Series(values, index=trade_dates, dtype="float64")


def test_log_returns_compare_consecutive_prices() -> None:
    prices = make_prices([100.0, 110.0, 99.0])

    returns = log_returns(prices)

    assert returns.tolist() == pytest.approx([math.log(1.1), math.log(0.9)])


def test_growth_rate_doubling_over_four_years_is_about_18_9_percent() -> None:
    prices = pd.Series(
        [100.0, 150.0, 200.0],
        index=[date(2020, 1, 1), date(2022, 1, 1), date(2024, 1, 1)],
    )
    years = (date(2024, 1, 1) - date(2020, 1, 1)).days / 365.25

    growth = compound_annual_growth_rate(prices)

    assert growth == pytest.approx(2 ** (1 / years) - 1)


@pytest.mark.parametrize(
    "prices",
    [
        pd.Series([100.0], index=[date(2024, 1, 1)]),
        pd.Series([100.0, 101.0], index=[date(2024, 1, 1), date(2024, 1, 1)]),
    ],
)
def test_growth_rate_needs_prices_on_two_different_days(prices: pd.Series) -> None:
    with pytest.raises(ValueError):
        compound_annual_growth_rate(prices)


def test_annualized_volatility_scales_daily_deviation_by_root_252() -> None:
    returns = pd.Series([0.01, -0.01, 0.01, -0.01])
    # Sample standard deviation of +-0.01 over four points is 0.01 * sqrt(4/3).
    expected = 0.01 * math.sqrt(4 / 3) * math.sqrt(252)

    volatility = annualized_volatility(returns)

    assert volatility == pytest.approx(expected)


def test_rolling_volatility_starts_once_the_window_is_full() -> None:
    returns = pd.Series([0.01, -0.01, 0.01, -0.01])

    rolling = rolling_volatility(returns, window_days=3)

    assert len(rolling) == 2


def test_drawdowns_measure_distance_below_running_peak() -> None:
    prices = make_prices([100.0, 120.0, 90.0, 130.0])

    underwater = drawdowns(prices)

    assert underwater.tolist() == pytest.approx([0.0, 0.0, -0.25, 0.0])


def test_largest_drawdowns_are_separate_episodes_deepest_first() -> None:
    prices = make_prices([100.0, 120.0, 90.0, 130.0, 117.0, 104.0, 140.0, 126.0])

    episodes = largest_drawdowns(prices, count=3)

    dates = [
        (episode.peak_date, episode.trough_date, episode.recovery_date)
        for episode in episodes
    ]
    assert dates == [
        (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)),
        (date(2024, 1, 4), date(2024, 1, 6), date(2024, 1, 7)),
        (date(2024, 1, 7), date(2024, 1, 8), None),
    ]
    assert [episode.depth for episode in episodes] == pytest.approx([-0.25, -0.2, -0.1])


def test_count_limits_the_number_of_episodes() -> None:
    prices = make_prices([100.0, 120.0, 90.0, 130.0, 117.0, 104.0, 140.0, 126.0])

    episodes = largest_drawdowns(prices, count=1)

    assert [episode.depth for episode in episodes] == [-0.25]
