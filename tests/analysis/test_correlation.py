import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analysis.correlation import (
    average_pairwise_correlation,
    cluster_order,
    correlation_clusters,
)


def test_average_pairwise_correlation_ignores_the_diagonal() -> None:
    base = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02])
    # A and B are identical (+1); C mirrors both (-1, -1). Mean of pairs is -1/3.
    returns = pd.DataFrame({"A": base, "B": base, "C": -base})

    average = average_pairwise_correlation(returns)

    assert average == pytest.approx(-1 / 3)


def test_average_pairwise_correlation_needs_two_columns() -> None:
    returns = pd.DataFrame({"A": [0.01, -0.02, 0.03]})

    with pytest.raises(ValueError, match="at least two columns"):
        average_pairwise_correlation(returns)


def test_cluster_order_places_co_moving_stocks_together() -> None:
    rng = np.random.default_rng(5)
    market = rng.normal(0, 0.01, 500)
    returns = pd.DataFrame(
        {
            "BANK_A": market + rng.normal(0, 0.002, 500),
            "PHARMA": rng.normal(0, 0.01, 500),
            "BANK_B": market + rng.normal(0, 0.002, 500),
        }
    )

    order = cluster_order(returns.corr())

    assert abs(order.index("BANK_A") - order.index("BANK_B")) == 1


def test_clusters_group_co_moving_holdings_into_one_bet() -> None:
    rng = np.random.default_rng(8)
    market = rng.normal(0, 0.01, 500)
    returns = pd.DataFrame(
        {
            "FUND_A": market + rng.normal(0, 0.001, 500),
            "FUND_B": market + rng.normal(0, 0.001, 500),
            "PHARMA": rng.normal(0, 0.01, 500),
        }
    )

    groups = correlation_clusters(returns.corr(), minimum_correlation=0.6)

    assert groups == [["FUND_A", "FUND_B"], ["PHARMA"]]


def test_single_holding_is_one_bet() -> None:
    returns = pd.DataFrame({"ONLY": [0.01, -0.02, 0.03]})

    groups = correlation_clusters(returns.corr(), minimum_correlation=0.6)

    assert groups == [["ONLY"]]
