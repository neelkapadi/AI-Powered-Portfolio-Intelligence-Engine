import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analytics.risk_contribution import risk_contributions


def make_returns(volatilities: dict[str, float], *, days: int = 2000) -> pd.DataFrame:
    """Independent returns with the given daily volatilities."""
    rng = np.random.default_rng(21)
    return pd.DataFrame(
        {
            name: rng.normal(0, volatility, days)
            for name, volatility in volatilities.items()
        }
    )


def test_contributions_add_up_to_one() -> None:
    returns = make_returns({"A": 0.01, "B": 0.02, "C": 0.015})

    shares = risk_contributions({"A": 0.2, "B": 0.5, "C": 0.3}, returns)

    assert sum(shares.values()) == pytest.approx(1.0)


def test_twice_as_volatile_holding_carries_four_times_the_risk() -> None:
    # Equal money, uncorrelated: variance shares are 0.25·4σ² : 0.25·σ² = 0.8 : 0.2.
    returns = make_returns({"VOLATILE": 0.02, "CALM": 0.01})

    shares = risk_contributions({"VOLATILE": 0.5, "CALM": 0.5}, returns)

    assert shares["VOLATILE"] == pytest.approx(0.8, abs=0.03)
    assert shares["CALM"] == pytest.approx(0.2, abs=0.03)


def test_holding_without_returns_raises() -> None:
    returns = make_returns({"A": 0.01})

    with pytest.raises(ValueError, match="No returns for"):
        risk_contributions({"A": 0.5, "B": 0.5}, returns)


def test_too_little_history_raises() -> None:
    returns = make_returns({"A": 0.01, "B": 0.01}, days=30)

    with pytest.raises(ValueError, match="need 60"):
        risk_contributions({"A": 0.5, "B": 0.5}, returns)
