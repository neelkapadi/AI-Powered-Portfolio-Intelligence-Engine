"""Hypothesis tests used to decide how returns should be modelled.

statsmodels ships no type information, so each call into it carries a narrow,
named suppression (AGENTS.md section 11.2) and its outputs are converted to
plain floats immediately. ``result_object=False`` pins today's tuple results,
which statsmodels plans to replace with result objects in a later release.
"""

import warnings
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd
from statsmodels.stats.diagnostic import het_arch  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from statsmodels.stats.stattools import jarque_bera  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from statsmodels.tools.sm_exceptions import (  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
    InterpolationWarning,
)
from statsmodels.tsa.stattools import adfuller, kpss  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

SIGNIFICANCE_LEVEL = 0.05


@dataclass(frozen=True)
class HypothesisTestResult:
    """Outcome of one hypothesis test at the 5% significance level."""

    test_name: str
    null_hypothesis: str
    statistic: float
    p_value: float

    @property
    def rejects_null(self) -> bool:
        return self.p_value < SIGNIFICANCE_LEVEL


class Stationarity(StrEnum):
    """Combined verdict of the ADF and KPSS tests."""

    STATIONARY = "stationary"
    NON_STATIONARY = "non-stationary"
    INCONCLUSIVE = "inconclusive"


def adf_test(series: pd.Series) -> HypothesisTestResult:
    """Augmented Dickey-Fuller test; the null is a unit root (non-stationary)."""
    outcome = adfuller(series.dropna(), autolag="AIC", result_object=False)  # pyright: ignore[reportUnknownVariableType]
    return HypothesisTestResult(
        test_name="ADF",
        null_hypothesis="unit root (non-stationary)",
        statistic=float(outcome[0]),  # pyright: ignore[reportUnknownArgumentType]
        p_value=float(outcome[1]),  # pyright: ignore[reportUnknownArgumentType]
    )


def kpss_test(series: pd.Series) -> HypothesisTestResult:
    """KPSS test around a constant; the null is stationarity.

    statsmodels reports p-values only between 0.01 and 0.10 and warns when the
    true value lies outside; the bound is kept, which does not change the
    5% decision.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        outcome = kpss(  # pyright: ignore[reportUnknownVariableType]
            series.dropna(), regression="c", nlags="auto", result_object=False
        )
    return HypothesisTestResult(
        test_name="KPSS",
        null_hypothesis="stationary",
        statistic=float(outcome[0]),  # pyright: ignore[reportUnknownArgumentType]
        p_value=float(outcome[1]),  # pyright: ignore[reportUnknownArgumentType]
    )


def classify_stationarity(
    adf: HypothesisTestResult, kpss_result: HypothesisTestResult
) -> Stationarity:
    """Combine ADF and KPSS, whose null hypotheses are opposite.

    Both must agree for a firm verdict; otherwise the result is inconclusive.
    """
    if adf.rejects_null and not kpss_result.rejects_null:
        return Stationarity.STATIONARY
    if not adf.rejects_null and kpss_result.rejects_null:
        return Stationarity.NON_STATIONARY
    return Stationarity.INCONCLUSIVE


def arch_lm_test(returns: pd.Series, *, lags: int = 10) -> HypothesisTestResult:
    """Engle's ARCH-LM test; the null is no volatility clustering."""
    outcome = het_arch(  # pyright: ignore[reportUnknownVariableType]
        returns.dropna() - returns.mean(), nlags=lags, result_object=False
    )
    return HypothesisTestResult(
        test_name=f"ARCH-LM ({lags} lags)",
        null_hypothesis="no volatility clustering",
        statistic=float(outcome[0]),  # pyright: ignore[reportUnknownArgumentType]
        p_value=float(outcome[1]),  # pyright: ignore[reportUnknownArgumentType]
    )


def jarque_bera_test(returns: pd.Series) -> HypothesisTestResult:
    """Jarque-Bera test; the null is normally distributed returns."""
    outcome = jarque_bera(returns.dropna())  # pyright: ignore[reportUnknownVariableType]
    return HypothesisTestResult(
        test_name="Jarque-Bera",
        null_hypothesis="normally distributed",
        statistic=float(outcome[0]),  # pyright: ignore[reportUnknownArgumentType]
        p_value=float(outcome[1]),  # pyright: ignore[reportUnknownArgumentType]
    )
