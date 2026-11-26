import math

import pandas as pd
import pytest

from portfolio_intel.forecasting.features import (
    ewma_volatility,
    forward_realized_volatility,
    garman_klass_volatility,
    largest_recent_move,
    parkinson_volatility,
    realized_volatility,
)

ROOT_252 = math.sqrt(252)


def test_realized_volatility_is_root_mean_square_annualized() -> None:
    returns = pd.Series([0.01, -0.01, 0.01])

    volatility = realized_volatility(returns, window_days=2)

    assert math.isnan(volatility.iloc[0])
    assert volatility.iloc[1:].tolist() == pytest.approx([0.01 * ROOT_252] * 2)


def test_target_uses_only_the_following_days() -> None:
    returns = pd.Series([0.05, 0.01, 0.03, 0.02])

    target = forward_realized_volatility(returns, horizon_days=2)

    # Day 0 looks at days 1-2; day 1 at days 2-3; days 2-3 lack a full window.
    assert target.iloc[0] == pytest.approx(
        math.sqrt((0.01**2 + 0.03**2) / 2) * ROOT_252
    )
    assert target.iloc[1] == pytest.approx(
        math.sqrt((0.03**2 + 0.02**2) / 2) * ROOT_252
    )
    assert target.iloc[2:].isna().all()


def test_features_do_not_change_when_the_future_changes() -> None:
    returns = pd.Series([0.01, -0.02, 0.015, -0.01, 0.02, -0.03])
    altered_future = pd.concat(
        [returns.iloc[:4], pd.Series([0.5, -0.5], index=returns.index[4:])]
    )

    original = realized_volatility(returns, window_days=3).iloc[:4]
    recomputed = realized_volatility(altered_future, window_days=3).iloc[:4]

    pd.testing.assert_series_equal(original, recomputed)


def test_ewma_follows_the_riskmetrics_recursion() -> None:
    returns = pd.Series([0.1, 0.0])
    # variance_0 = 0.1² = 0.01; variance_1 = 0.94 x 0.01 + 0.06 x 0 = 0.0094.

    volatility = ewma_volatility(returns)

    assert volatility.tolist() == pytest.approx(
        [math.sqrt(0.01) * ROOT_252, math.sqrt(0.0094) * ROOT_252]
    )


def test_parkinson_volatility_from_a_constant_range() -> None:
    # ln(high / low) = 1 every day, so daily variance is 1 / (4 ln 2).
    high = pd.Series([math.e, math.e])
    low = pd.Series([1.0, 1.0])

    volatility = parkinson_volatility(high, low, window_days=2)

    assert volatility.iloc[1] == pytest.approx(
        math.sqrt(1 / (4 * math.log(2))) * ROOT_252
    )


def test_garman_klass_is_zero_when_prices_never_move() -> None:
    flat = pd.Series([100.0, 100.0, 100.0])

    volatility = garman_klass_volatility(flat, flat, flat, flat, window_days=2)

    assert volatility.iloc[1:].tolist() == [0.0, 0.0]


def test_largest_recent_move_is_the_biggest_absolute_return() -> None:
    returns = pd.Series([0.01, -0.04, 0.02, 0.0])

    largest = largest_recent_move(returns, window_days=3)

    assert largest.iloc[2:].tolist() == [0.04, 0.04]
