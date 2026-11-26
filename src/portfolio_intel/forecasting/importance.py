"""Which features a fitted model relies on (permutation importance)."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from portfolio_intel.forecasting.dataset import TARGET_COLUMN
from portfolio_intel.forecasting.evaluation import qlike_loss

PredictFunction = Callable[[pd.DataFrame], NDArray[np.float64]]


def permutation_importance(
    predict: PredictFunction,
    test: pd.DataFrame,
    *,
    features: list[str],
    seed: int = 7,
) -> dict[str, float]:
    """Rise in QLIKE when each feature's values are shuffled across test rows.

    A large rise means the model relies on that feature; near zero means it
    does not. Shuffling breaks the feature's link to the target while keeping
    its distribution. Features are returned most important first.
    """
    rng = np.random.default_rng(seed)
    realized = test[TARGET_COLUMN].to_numpy(dtype=np.float64)
    baseline = qlike_loss(predict(test), realized)
    importance: dict[str, float] = {}
    for feature in features:
        shuffled = test.copy()
        shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
        importance[feature] = qlike_loss(predict(shuffled), realized) - baseline
    return dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))
