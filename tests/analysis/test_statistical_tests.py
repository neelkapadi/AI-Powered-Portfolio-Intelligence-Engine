import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analysis.statistical_tests import (
    HypothesisTestResult,
    Stationarity,
    adf_test,
    arch_lm_test,
    classify_stationarity,
    jarque_bera_test,
    kpss_test,
)

SAMPLE_SIZE = 1500


def white_noise(seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0, 0.01, SAMPLE_SIZE))


def random_walk(seed: int) -> pd.Series:
    return white_noise(seed).cumsum() + 10


def garch_returns(seed: int) -> pd.Series:
    """GARCH(1,1) returns: big moves are followed by big moves."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 0.00001, 0.15, 0.80
    variance = omega / (1 - alpha - beta)
    values: list[float] = []
    for shock in rng.standard_normal(SAMPLE_SIZE):
        value = float(np.sqrt(variance) * shock)
        values.append(value)
        variance = omega + alpha * value**2 + beta * variance
    return pd.Series(values)


def test_white_noise_is_classified_stationary() -> None:
    series = white_noise(seed=1)

    verdict = classify_stationarity(adf_test(series), kpss_test(series))

    assert verdict is Stationarity.STATIONARY


def test_random_walk_is_classified_non_stationary() -> None:
    series = random_walk(seed=1)

    verdict = classify_stationarity(adf_test(series), kpss_test(series))

    assert verdict is Stationarity.NON_STATIONARY


def test_disagreeing_tests_are_inconclusive() -> None:
    both_reject = HypothesisTestResult("ADF", "unit root", -5.0, 0.001)
    kpss_rejects = HypothesisTestResult("KPSS", "stationary", 1.0, 0.01)

    verdict = classify_stationarity(both_reject, kpss_rejects)

    assert verdict is Stationarity.INCONCLUSIVE


def test_arch_lm_detects_volatility_clustering() -> None:
    result = arch_lm_test(garch_returns(seed=2))

    assert result.rejects_null


def test_arch_lm_finds_no_clustering_in_white_noise() -> None:
    result = arch_lm_test(white_noise(seed=2))

    assert not result.rejects_null


def test_jarque_bera_accepts_normal_returns() -> None:
    result = jarque_bera_test(white_noise(seed=3))

    assert not result.rejects_null


def test_jarque_bera_rejects_fat_tailed_returns() -> None:
    rng = np.random.default_rng(3)
    fat_tailed = pd.Series(rng.standard_t(df=3, size=SAMPLE_SIZE))

    result = jarque_bera_test(fat_tailed)

    assert result.rejects_null


@pytest.mark.parametrize(("p_value", "expected"), [(0.049, True), (0.05, False)])
def test_rejection_uses_five_percent_significance(
    p_value: float, expected: bool
) -> None:
    result = HypothesisTestResult("ADF", "unit root", -3.0, p_value)

    assert result.rejects_null is expected
