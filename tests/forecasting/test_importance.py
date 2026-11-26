import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from portfolio_intel.forecasting.dataset import TARGET_COLUMN
from portfolio_intel.forecasting.importance import permutation_importance


def predict_from_vix(rows: pd.DataFrame) -> NDArray[np.float64]:
    """A model that uses India VIX and ignores everything else."""
    return rows["india_vix"].to_numpy(dtype=np.float64)


def test_only_the_feature_the_model_uses_matters() -> None:
    rng = np.random.default_rng(4)
    test = pd.DataFrame(
        {"india_vix": rng.uniform(0.1, 0.4, 500), "rv_21": rng.uniform(0.1, 0.4, 500)}
    )
    test[TARGET_COLUMN] = test["india_vix"]

    importance = permutation_importance(
        predict_from_vix, test, features=["rv_21", "india_vix"]
    )

    assert list(importance) == ["india_vix", "rv_21"]
    assert importance["india_vix"] > 0.05
    assert importance["rv_21"] == pytest.approx(0.0)
