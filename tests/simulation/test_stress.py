import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analytics.look_through import StockExposure
from portfolio_intel.simulation.stress import (
    StressScenario,
    episode_return,
    historical_stress,
    holding_betas,
    market_shock,
    sector_shock,
)

DAYS = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(10)]
SCENARIO = StressScenario("Test fall", DAYS[2], DAYS[5])


def test_market_shock_scales_by_beta() -> None:
    result = market_shock({"ABC": 1.0}, {"ABC": 1.5}, shock=-0.10)

    assert result.portfolio_return == pytest.approx(-0.15)


def test_sector_shock_uses_look_through_exposure() -> None:
    exposures = [
        StockExposure("TCS", 0.30, 0.10),
        StockExposure("INFY", 0.0, 0.20),
        StockExposure("HDFCBANK", 0.40, 0.0),
    ]
    sectors = {"TCS": "IT", "INFY": "IT", "HDFCBANK": "Banks"}

    result = sector_shock(exposures, sectors, sector="IT", shock=-0.20)

    # IT exposure is 0.6 (0.4 TCS + 0.2 INFY through funds); 0.6 x -20% = -12%.
    assert result.portfolio_return == pytest.approx(-0.12)


def test_beta_of_a_holding_moving_twice_the_market() -> None:
    rng = np.random.default_rng(2)
    market = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))))
    holding = pd.DataFrame({"ABC": 100 * np.exp(2 * np.log(market / 100))})

    betas = holding_betas(holding, market)

    assert betas["ABC"] == pytest.approx(2.0)


def test_episode_return_is_nan_without_a_starting_price() -> None:
    prices = pd.Series([np.nan, np.nan, np.nan, np.nan, 110.0, 99.0], index=DAYS[:6])

    move = episode_return(prices, SCENARIO)

    assert math.isnan(move)


def test_unlisted_holding_uses_beta_times_the_market_move() -> None:
    market = pd.Series(np.linspace(100, 91, 10), index=DAYS)
    listed = [100, 100, 100, 100, 100, 80, 80, 80, 80, 80]
    prices = pd.DataFrame(
        {"OLD": listed, "NEW": [np.nan] * 6 + [50, 50, 50, 50]}, index=DAYS
    )
    market_move = market[DAYS[5]] / market[DAYS[2]] - 1

    result = historical_stress(
        {"OLD": 0.5, "NEW": 0.5}, prices, market, {"OLD": 1.0, "NEW": 2.0}, SCENARIO
    )

    assert result is not None
    assert result.proxied_holdings == ("NEW",)
    assert result.portfolio_return == pytest.approx(
        0.5 * -0.20 + 0.5 * 2.0 * market_move
    )


def test_scenario_before_market_data_is_skipped() -> None:
    market = pd.Series(np.linspace(100, 91, 10), index=DAYS)
    early = StressScenario("Before data", date(2020, 3, 1), date(2020, 3, 23))

    result = historical_stress(
        {"ABC": 1.0}, market.to_frame("ABC"), market, {"ABC": 1.0}, early
    )

    assert result is None


def test_episode_after_the_data_ends_is_not_reported_as_flat() -> None:
    prices = pd.Series([100.0] * 10, index=DAYS)
    later = StressScenario("After data", date(2024, 6, 3), date(2024, 6, 4))

    move = episode_return(prices, later)

    assert math.isnan(move)
