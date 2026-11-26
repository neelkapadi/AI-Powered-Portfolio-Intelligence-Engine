import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.simulation.historical import (
    InsufficientSimulationHistoryError,
    loss_quantiles,
    normal_tail_risk,
    simulate_monthly_returns,
    simulate_tail_risk,
    standardized_shocks,
)

DAYS = [date(2023, 1, 2) + timedelta(days=offset) for offset in range(600)]


def make_prices(columns: list[str], *, count: int = 600, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count))) for c in columns}
    return pd.DataFrame(data, index=DAYS[:count])


def test_one_repeated_day_gives_the_same_month_on_every_path() -> None:
    # One day of shocks (1, -1) with daily volatilities 1% and 2%.
    shocks = np.array([[1.0, -1.0]])
    daily_volatility = np.array([0.01, 0.02])
    weights = np.array([0.5, 0.5])
    expected = 0.5 * math.expm1(21 * 0.01) + 0.5 * math.expm1(-21 * 0.02)

    monthly = simulate_monthly_returns(shocks, daily_volatility, weights, paths=50)

    assert monthly.tolist() == pytest.approx([expected] * 50)


def test_var_and_cvar_of_a_known_set_of_returns() -> None:
    # Returns -0.50, -0.49, ..., 0.49. The 5% quantile lies 95% of the way from
    # -0.46 to -0.45; the five returns at or below it average -0.48.
    returns = np.arange(-50, 50) / 100

    value_at_risk, shortfall = loss_quantiles(returns, confidence=0.95)

    assert value_at_risk == pytest.approx(0.4505)
    assert shortfall == pytest.approx(0.48)


def test_normal_tail_risk_matches_textbook_values() -> None:
    value_at_risk, shortfall = normal_tail_risk(0.10, confidence=0.99)

    assert value_at_risk == pytest.approx(0.23263, abs=1e-5)
    assert shortfall == pytest.approx(0.26652, abs=1e-5)


def test_shocks_divide_returns_by_the_previous_days_volatility() -> None:
    prices = make_prices(["ABC"], count=40)

    shocks = standardized_shocks(prices)

    # The first day has no return and the second no previous volatility.
    assert shocks.index[0] == DAYS[2]
    assert shocks["ABC"].abs().max() < 10


def test_simulation_is_ordered_and_repeatable() -> None:
    prices = make_prices(["ABC", "XYZ"])
    weights = {"ABC": 0.6, "XYZ": 0.4}
    forecasts = {"ABC": 0.20, "XYZ": 0.30}

    first = simulate_tail_risk(prices, weights, forecasts, paths=4000)
    second = simulate_tail_risk(prices, weights, forecasts, paths=4000)

    assert first == second
    assert 0 < first.value_at_risk_95 < first.expected_shortfall_95
    assert first.value_at_risk_95 < first.value_at_risk_99 < first.expected_shortfall_99


def test_higher_forecast_volatility_means_higher_var() -> None:
    prices = make_prices(["ABC"])

    calm = simulate_tail_risk(prices, {"ABC": 1.0}, {"ABC": 0.15}, paths=4000)
    stormy = simulate_tail_risk(prices, {"ABC": 1.0}, {"ABC": 0.30}, paths=4000)

    assert stormy.value_at_risk_95 > calm.value_at_risk_95 * 1.8


def test_too_little_history_raises() -> None:
    prices = make_prices(["ABC"], count=100)

    with pytest.raises(InsufficientSimulationHistoryError, match="need 250"):
        simulate_tail_risk(prices, {"ABC": 1.0}, {"ABC": 0.2})
