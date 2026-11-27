from datetime import date

import pandas as pd
import pytest

from portfolio_intel.analytics.history import (
    TRAILING_PERIODS,
    growth_comparison,
    trailing_return,
    trailing_returns,
)

MONDAY = date(2026, 3, 2)
TUESDAY = date(2026, 3, 3)
WEDNESDAY = date(2026, 3, 4)
THURSDAY = date(2026, 3, 5)


def test_benchmarks_are_rebased_to_the_portfolios_first_day() -> None:
    portfolio_growth = pd.Series([1.0, 1.1, 1.21], index=[TUESDAY, WEDNESDAY, THURSDAY])
    closes = pd.DataFrame(
        {"Nifty 50": [90.0, 200.0, 220.0, 210.0]},
        index=[MONDAY, TUESDAY, WEDNESDAY, THURSDAY],
    )

    growth = growth_comparison(portfolio_growth, closes)

    assert list(growth.index) == [TUESDAY, WEDNESDAY, THURSDAY]
    assert list(growth["Portfolio"]) == [1.0, 1.1, 1.21]
    assert list(growth["Nifty 50"]) == pytest.approx([1.0, 1.1, 1.05])


def test_a_day_without_an_index_close_keeps_the_previous_level() -> None:
    portfolio_growth = pd.Series([1.0, 1.0, 1.0], index=[TUESDAY, WEDNESDAY, THURSDAY])
    closes = pd.DataFrame(
        {"Nifty 500": [100.0, None, 120.0]}, index=[TUESDAY, WEDNESDAY, THURSDAY]
    )

    growth = growth_comparison(portfolio_growth, closes)

    assert list(growth["Nifty 500"]) == pytest.approx([1.0, 1.0, 1.2])


def test_benchmark_missing_on_the_first_day_raises_value_error() -> None:
    portfolio_growth = pd.Series([1.0, 1.1], index=[TUESDAY, WEDNESDAY])
    closes = pd.DataFrame({"Nifty 50": [None, 105.0]}, index=[TUESDAY, WEDNESDAY])

    with pytest.raises(ValueError, match="needs a close"):
        growth_comparison(portfolio_growth, closes)


def daily_levels(start: date, values: list[float]) -> pd.Series:
    """Levels on consecutive calendar days from ``start``."""
    days = pd.date_range(start, periods=len(values), freq="D").date
    return pd.Series(values, index=days)


def test_one_week_return_compares_with_the_level_seven_days_earlier() -> None:
    levels = daily_levels(MONDAY, [100.0, 101, 102, 103, 104, 105, 106, 110])

    result = trailing_return(levels, pd.DateOffset(weeks=1))

    assert result == pytest.approx(0.10)


def test_period_starting_on_a_holiday_uses_the_previous_close() -> None:
    # No level on Wednesday, the day a one-week period ending next Wednesday starts.
    levels = pd.Series(
        [100.0, 104.0, 130.0], index=[TUESDAY, THURSDAY, date(2026, 3, 11)]
    )

    result = trailing_return(levels, pd.DateOffset(weeks=1))

    assert result == pytest.approx(0.30)


@pytest.mark.parametrize(
    "levels",
    [
        daily_levels(MONDAY, [100.0, 101, 102]),
        pd.Series([None, None], index=[MONDAY, TUESDAY], dtype=float),
    ],
)
def test_history_shorter_than_the_period_gives_none(levels: pd.Series) -> None:
    result = trailing_return(levels, pd.DateOffset(weeks=1))

    assert result is None


def test_trailing_returns_cover_every_column_and_period() -> None:
    levels = pd.DataFrame(
        {"ABC": [100.0] * 10, "XYZ": [50.0] * 10},
        index=pd.date_range(MONDAY, periods=10, freq="D").date,
    )

    returns = trailing_returns(levels)

    assert list(returns) == ["ABC", "XYZ"]
    assert list(returns["ABC"]) == list(TRAILING_PERIODS)
    assert returns["ABC"]["1 week"] == pytest.approx(0.0)
    assert returns["ABC"]["1 year"] is None
