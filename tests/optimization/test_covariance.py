from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.forecasting.portfolio_forecast import InsufficientHistoryError
from portfolio_intel.optimization.covariance import (
    forecast_covariance,
    shrunk_correlation,
)

DAYS = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(300)]


def make_prices(count: int, *, seed: int = 3) -> pd.DataFrame:
    # B follows A closely; C is unrelated.
    rng = np.random.default_rng(seed)
    first = rng.normal(0, 0.01, count)
    second = first + rng.normal(0, 0.005, count)
    third = rng.normal(0, 0.01, count)
    returns = {"A": first, "B": second, "C": third}
    return pd.DataFrame(
        {name: 100 * np.exp(np.cumsum(values)) for name, values in returns.items()},
        index=DAYS[:count],
    )


def test_shrinkage_pulls_correlations_towards_zero() -> None:
    prices = make_prices(300)
    sample = prices.apply(np.log).diff().tail(252).corr().to_numpy()

    matrix = shrunk_correlation(prices, as_of=DAYS[-1]).to_numpy()

    assert np.diag(matrix).tolist() == pytest.approx([1.0] * 3)
    assert 0 < matrix[0, 1] < sample[0, 1]
    assert abs(matrix[0, 2]) <= abs(sample[0, 2])


def test_too_few_common_days_raise() -> None:
    prices = make_prices(50)

    with pytest.raises(InsufficientHistoryError, match="need 60"):
        shrunk_correlation(prices, as_of=DAYS[49])


def test_covariance_scales_correlation_by_both_volatilities() -> None:
    correlation = pd.DataFrame(
        [[1.0, 0.5], [0.5, 1.0]], index=["A", "B"], columns=["A", "B"]
    )

    covariance = forecast_covariance({"B": 0.2, "A": 0.1}, correlation)

    assert covariance.index.tolist() == ["B", "A"]
    assert covariance.to_numpy().ravel().tolist() == pytest.approx(
        [0.04, 0.01, 0.01, 0.01]
    )
