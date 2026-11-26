import math

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.baselines import (
    EwmaModel,
    GarchParameters,
    HarModel,
    NaiveModel,
    fit_garch_parameters,
    garch_average_variance,
    garch_variance_path,
)
from portfolio_intel.forecasting.dataset import TARGET_COLUMN

PARAMETERS = GarchParameters(omega=0.05, alpha=0.10, beta=0.85)  # long-run variance 1.0


def test_variance_path_follows_the_garch_recursion() -> None:
    returns = np.array([2.0, 0.0])
    # var_1 = 0.05 + 0.10 x 4 + 0.85 x 1.0 = 1.30; var_2 = 0.05 + 0 + 0.85 x 1.30.

    path = garch_variance_path(returns, PARAMETERS)

    assert path.tolist() == pytest.approx([1.30, 0.05 + 0.85 * 1.30])


def test_average_variance_matches_summing_each_future_day() -> None:
    next_day = np.array([2.0])
    phi, long_run, horizon = 0.95, 1.0, 21
    expected = np.mean(
        [long_run + phi ** (h - 1) * (2.0 - long_run) for h in range(1, 22)]
    )

    average = garch_average_variance(next_day, PARAMETERS, horizon_days=horizon)

    assert average[0] == pytest.approx(expected)


def test_average_variance_stays_at_the_long_run_level() -> None:
    average = garch_average_variance(np.array([1.0]), PARAMETERS, horizon_days=21)

    assert average[0] == pytest.approx(1.0)


def test_garch_fit_recovers_persistence_of_a_simulated_series() -> None:
    rng = np.random.default_rng(4)
    variance = 1.0
    values: list[float] = []
    for shock in rng.standard_normal(4000):
        value = math.sqrt(variance) * shock
        values.append(value)
        variance = 0.05 + 0.10 * value**2 + 0.85 * variance

    estimate = fit_garch_parameters(pd.Series(values))

    assert estimate.persistence == pytest.approx(0.95, abs=0.03)


def make_rows(count: int) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    rows = pd.DataFrame(
        {
            "rv_5": rng.uniform(0.1, 0.5, count),
            "rv_21": rng.uniform(0.1, 0.5, count),
            "rv_63": rng.uniform(0.1, 0.5, count),
            "ewma_volatility": rng.uniform(0.1, 0.5, count),
        }
    )
    log_target = (
        0.1
        + 0.5 * np.log(rows["rv_5"])
        + 0.3 * np.log(rows["rv_21"])
        + 0.2 * np.log(rows["rv_63"])
    )
    rows[TARGET_COLUMN] = np.exp(log_target)
    return rows


def test_har_recovers_an_exact_log_linear_relationship() -> None:
    rows = make_rows(200)
    model = HarModel()

    model.fit(rows)

    assert model.coefficients.tolist() == pytest.approx([0.1, 0.5, 0.3, 0.2])
    assert model.predict(rows, rows).tolist() == pytest.approx(
        rows[TARGET_COLUMN].tolist()
    )


def test_naive_and_ewma_forecasts_are_their_feature_columns() -> None:
    rows = make_rows(5)

    naive = NaiveModel().predict(rows, rows)
    ewma = EwmaModel().predict(rows, rows)

    assert naive.tolist() == rows["rv_21"].tolist()
    assert ewma.tolist() == rows["ewma_volatility"].tolist()
