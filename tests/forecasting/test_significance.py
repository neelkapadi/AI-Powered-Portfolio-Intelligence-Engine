from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.significance import (
    compare_models,
    diebold_mariano,
    newey_west_variance,
)


def test_newey_west_without_lags_is_the_variance_of_the_mean() -> None:
    series = np.array([1.0, 2.0, 3.0, 4.0])
    # Population variance 1.25, divided by 4 observations.

    variance = newey_west_variance(series, lags=0)

    assert variance == pytest.approx(1.25 / 4)


def test_noise_around_zero_is_not_significant() -> None:
    rng = np.random.default_rng(1)

    _, p_value = diebold_mariano(rng.normal(0, 1, 2000), lags=5)

    assert p_value > 0.05


def test_a_consistent_difference_is_significant() -> None:
    rng = np.random.default_rng(2)

    statistic, p_value = diebold_mariano(rng.normal(-0.5, 1, 2000), lags=5)

    assert statistic < 0
    assert p_value < 0.001


def test_identical_losses_cannot_be_tested() -> None:
    with pytest.raises(ValueError, match="no variation"):
        diebold_mariano(np.zeros(100), lags=5)


def test_too_few_days_cannot_be_tested() -> None:
    with pytest.raises(ValueError, match="more observations"):
        diebold_mariano(np.ones(10), lags=20)


def test_better_model_shows_a_negative_significant_difference() -> None:
    rng = np.random.default_rng(3)
    days = [date(2024, 1, 1) + timedelta(days=d) for d in range(400)]
    realized = rng.uniform(0.15, 0.4, len(days))
    rows: list[tuple[str, date, float, float]] = []
    for day, actual in zip(days, realized, strict=True):
        rows.append(("GOOD", day, actual * rng.uniform(0.95, 1.05), actual))
        rows.append(("POOR", day, actual * rng.uniform(0.5, 1.5), actual))
    predictions = pd.DataFrame(
        rows, columns=["model", "trade_date", "forecast", "realized"]
    )
    predictions["symbol"] = "ABC"

    result = compare_models(predictions, "GOOD", "POOR")

    assert result.days == 400
    assert result.mean_difference < 0
    assert result.p_value < 0.001
