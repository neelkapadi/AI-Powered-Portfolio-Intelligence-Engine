"""Four risk-based ways to weight the same holdings.

None of them needs a forecast of returns, which Part 2 found unpredictable;
they only use the covariance forecast.

- Inverse volatility: weight proportional to 1 / volatility. Ignores
  correlations.
- Minimum variance: the weights with the lowest forecast volatility.
  Tends to pile into the calmest holdings, so limits matter most here.
- Equal risk contribution (risk parity): every holding contributes the same
  share of portfolio variance.
- Hierarchical risk parity (HRP, Lopez de Prado 2016): orders holdings so
  that similar ones sit together, then splits weight between halves of the
  list in inverse proportion to their variance. Robust to a noisy covariance
  because it never inverts it.

Minimum variance and equal risk contribution are optimized under the
holding and sector limits. Inverse volatility and HRP are simple rules, so
they are reported as they come, with any limit they break.

scipy's optimizers ship without complete type information, so calls into them
carry narrow, named suppressions (AGENTS.md section 11.2).
"""

from collections.abc import Callable
from enum import StrEnum

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from portfolio_intel.analysis.correlation import cluster_order
from portfolio_intel.optimization.limits import LIMIT_TOLERANCE, WeightLimits

MAXIMUM_ITERATIONS = 1000
FUNCTION_TOLERANCE = 1e-12

type Vector = NDArray[np.float64]


class AllocationMethod(StrEnum):
    """The allocation rules this module offers."""

    INVERSE_VOLATILITY = "Inverse volatility"
    MINIMUM_VARIANCE = "Minimum variance"
    EQUAL_RISK = "Equal risk contribution"
    HIERARCHICAL_RISK_PARITY = "Hierarchical risk parity"


class OptimizationError(RuntimeError):
    """The optimizer did not find weights that meet the limits."""


def inverse_volatility_weights(covariance: pd.DataFrame) -> pd.Series:
    """Weights proportional to 1 / volatility, summing to 1."""
    inverse = 1 / np.sqrt(np.diag(covariance.to_numpy(dtype=np.float64)))
    return pd.Series(inverse / inverse.sum(), index=covariance.index)


def optimize_under_limits(
    objective: Callable[[Vector], float],
    covariance: pd.DataFrame,
    limits: WeightLimits,
) -> pd.Series:
    """Minimize ``objective`` over long-only weights that meet ``limits``.

    Starts from inverse-volatility weights.

    Raises:
        OptimizationError: The optimizer fails or its answer breaks a limit.
    """
    count = covariance.shape[0]
    exposures = limits.sector_exposures[covariance.index].to_numpy(dtype=np.float64)

    def weights_sum_to_one(weights: Vector) -> float:
        return float(weights.sum()) - 1.0

    def room_below_sector_cap(weights: Vector) -> Vector:
        return limits.sector_cap - exposures @ weights

    constraints: list[dict[str, object]] = [{"type": "eq", "fun": weights_sum_to_one}]
    if exposures.shape[0] > 0:
        constraints.append({"type": "ineq", "fun": room_below_sector_cap})

    result = minimize(  # pyright: ignore[reportUnknownVariableType]
        objective,
        x0=inverse_volatility_weights(covariance).to_numpy(),
        method="SLSQP",
        bounds=[(0.0, limits.holding_cap)] * count,
        constraints=constraints,
        options={"maxiter": MAXIMUM_ITERATIONS, "ftol": FUNCTION_TOLERANCE},
    )
    weights: Vector = np.asarray(result.x, dtype=np.float64)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    if not result.success:  # pyright: ignore[reportUnknownMemberType]
        raise OptimizationError(f"Optimizer failed: {result.message}")  # pyright: ignore[reportUnknownMemberType]

    # Remove tiny negative values left by the solver, then check the limits.
    weights = np.clip(weights, 0.0, None)
    weights = weights / weights.sum()
    if (
        exposures.shape[0] > 0
        and (exposures @ weights > limits.sector_cap + LIMIT_TOLERANCE).any()
    ):
        raise OptimizationError("Optimizer answer breaks the sector limit")
    return pd.Series(weights, index=covariance.index)


def minimum_variance_weights(
    covariance: pd.DataFrame, limits: WeightLimits
) -> pd.Series:
    """The weights with the lowest forecast variance within the limits."""
    matrix = covariance.to_numpy(dtype=np.float64)

    def variance(weights: Vector) -> float:
        return float(weights @ matrix @ weights)

    return optimize_under_limits(variance, covariance, limits)


def risk_shares(weights: Vector, matrix: Vector) -> Vector:
    """Each holding's share of portfolio variance: w_i (Cov w)_i / w' Cov w."""
    contributions = weights * (matrix @ weights)
    return contributions / contributions.sum()


def equal_risk_weights(covariance: pd.DataFrame, limits: WeightLimits) -> pd.Series:
    """Weights whose risk shares are as close to equal as the limits allow."""
    matrix = covariance.to_numpy(dtype=np.float64)
    target = 1 / covariance.shape[0]

    def distance_from_equal(weights: Vector) -> float:
        return float(((risk_shares(weights, matrix) - target) ** 2).sum())

    return optimize_under_limits(distance_from_equal, covariance, limits)


def cluster_variance(covariance: pd.DataFrame, members: list[str]) -> float:
    """Variance of a group weighted by inverse variance, as HRP prescribes."""
    block = covariance.loc[members, members].to_numpy(dtype=np.float64)
    inverse = 1 / np.diag(block)
    weights = inverse / inverse.sum()
    return float(weights @ block @ weights)


def hierarchical_risk_parity_weights(covariance: pd.DataFrame) -> pd.Series:
    """HRP weights by recursive bisection of the cluster-ordered holdings."""
    volatility = np.sqrt(np.diag(covariance.to_numpy(dtype=np.float64)))
    correlation = pd.DataFrame(
        covariance.to_numpy(dtype=np.float64) / np.outer(volatility, volatility),
        index=covariance.index,
        columns=covariance.columns,
    )
    order = cluster_order(correlation)

    weights = pd.Series(1.0, index=order)
    groups = [order]
    while groups:
        smaller_groups: list[list[str]] = []
        for group in groups:
            if len(group) < 2:
                continue
            # Split the group in two and give the calmer half more weight.
            middle = len(group) // 2
            left, right = group[:middle], group[middle:]
            left_variance = cluster_variance(covariance, left)
            right_variance = cluster_variance(covariance, right)
            left_share = 1 - left_variance / (left_variance + right_variance)
            weights[left] *= left_share
            weights[right] *= 1 - left_share
            smaller_groups.extend([left, right])
        groups = smaller_groups
    return weights[covariance.index]


def allocate(
    method: AllocationMethod, covariance: pd.DataFrame, limits: WeightLimits
) -> pd.Series:
    """Weights from one method, in the order of ``covariance``."""
    match method:
        case AllocationMethod.INVERSE_VOLATILITY:
            return inverse_volatility_weights(covariance)
        case AllocationMethod.MINIMUM_VARIANCE:
            return minimum_variance_weights(covariance, limits)
        case AllocationMethod.EQUAL_RISK:
            return equal_risk_weights(covariance, limits)
        case AllocationMethod.HIERARCHICAL_RISK_PARITY:
            return hierarchical_risk_parity_weights(covariance)
