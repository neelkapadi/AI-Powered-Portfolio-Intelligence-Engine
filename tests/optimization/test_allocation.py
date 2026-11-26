import numpy as np
import pandas as pd
import pytest

from portfolio_intel.optimization.allocation import (
    equal_risk_weights,
    hierarchical_risk_parity_weights,
    inverse_volatility_weights,
    minimum_variance_weights,
)
from portfolio_intel.optimization.limits import WeightLimits


def make_covariance(
    volatilities: list[float], correlation: list[list[float]]
) -> pd.DataFrame:
    names = [f"H{position}" for position in range(len(volatilities))]
    sigma = np.array(volatilities)
    matrix = np.outer(sigma, sigma) * np.array(correlation)
    return pd.DataFrame(matrix, index=names, columns=names)


def no_limits(covariance: pd.DataFrame) -> WeightLimits:
    return WeightLimits(
        holding_cap=1.0,
        sector_exposures=pd.DataFrame(columns=covariance.columns, dtype=float),
        sector_cap=1.0,
    )


def test_inverse_volatility_gives_the_calmer_holding_twice_the_weight() -> None:
    covariance = make_covariance([0.1, 0.2], [[1, 0.5], [0.5, 1]])

    weights = inverse_volatility_weights(covariance)

    assert weights.tolist() == pytest.approx([2 / 3, 1 / 3])


def test_minimum_variance_weights_uncorrelated_holdings_by_inverse_variance() -> None:
    # Variances 0.01 and 0.04: weights in the ratio 4:1.
    covariance = make_covariance([0.1, 0.2], [[1, 0], [0, 1]])

    weights = minimum_variance_weights(covariance, no_limits(covariance))

    assert weights.tolist() == pytest.approx([0.8, 0.2], abs=1e-5)


def test_equal_risk_weights_give_every_holding_the_same_share_of_risk() -> None:
    covariance = make_covariance(
        [0.15, 0.25, 0.40], [[1, 0.3, 0.6], [0.3, 1, 0.2], [0.6, 0.2, 1]]
    )

    weights = equal_risk_weights(covariance, no_limits(covariance)).to_numpy()

    contributions = weights * (covariance.to_numpy() @ weights)
    assert (contributions / contributions.sum()).tolist() == pytest.approx(
        [1 / 3] * 3, abs=1e-4
    )


def test_hrp_splits_weight_equally_between_two_independent_clusters() -> None:
    # H0 and H2 move together, as do H1 and H3; the pairs are unrelated.
    # Equal volatilities, so each pair gets half and each holding a quarter.
    covariance = make_covariance(
        [0.2] * 4,
        [[1, 0, 0.8, 0], [0, 1, 0, 0.8], [0.8, 0, 1, 0], [0, 0.8, 0, 1]],
    )

    weights = hierarchical_risk_parity_weights(covariance)

    assert weights.index.tolist() == ["H0", "H1", "H2", "H3"]
    assert weights.tolist() == pytest.approx([0.25] * 4)


def test_constrained_weights_respect_the_holding_and_sector_caps() -> None:
    # Unconstrained, minimum variance would put 80% in the calm H0.
    covariance = make_covariance([0.1, 0.2, 0.3], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    sectors = pd.DataFrame(
        [[1.0, 1.0, 0.0]], index=["Banks"], columns=covariance.columns
    )
    limits = WeightLimits(holding_cap=0.5, sector_exposures=sectors, sector_cap=0.6)

    weights = minimum_variance_weights(covariance, limits)

    assert weights.max() <= 0.5 + 1e-9
    assert weights["H0"] + weights["H1"] <= 0.6 + 1e-9
    assert weights.sum() == pytest.approx(1.0)
