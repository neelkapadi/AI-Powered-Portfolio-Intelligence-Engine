"""Machine-learning volatility models: gradient boosting and an MLP.

All models learn log volatility from log features (logs keep forecasts
positive and stop a few crisis days dominating the fit), then convert back
with Duan's smearing factor, as the HAR baseline does.

Settings are chosen on a time-based validation set: the last year of each
training window. scikit-learn's built-in early stopping would instead hold out
a random sample of rows, mixing dates, so it is not used.

scikit-learn ships without complete type information, so calls into it carry
narrow, named suppressions (AGENTS.md section 11.2).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import product
from typing import Any, Protocol, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor  # pyright: ignore[reportMissingTypeStubs]
from sklearn.neural_network import MLPRegressor  # pyright: ignore[reportMissingTypeStubs]
from sklearn.pipeline import make_pipeline  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from sklearn.preprocessing import StandardScaler  # pyright: ignore[reportMissingTypeStubs]

from portfolio_intel.forecasting.dataset import FEATURE_COLUMNS, TARGET_COLUMN
from portfolio_intel.forecasting.evaluation import qlike_loss

RANDOM_SEED = 7
VALIDATION_DAYS = 365
# Floor before taking logs: a stock suspended for a week has a zero largest move.
LOG_FLOOR = 1e-6


class Regressor(Protocol):
    """The scikit-learn estimator methods the models use."""

    def fit(
        self, features: NDArray[np.float64], target: NDArray[np.float64]
    ) -> Any: ...

    def predict(self, features: NDArray[np.float64]) -> NDArray[np.float64]: ...


def log_features(rows: pd.DataFrame) -> NDArray[np.float64]:
    """All model features in logs, one row per panel row."""
    values = rows[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    return np.asarray(np.log(np.maximum(values, LOG_FLOOR)), dtype=np.float64)


def log_target(rows: pd.DataFrame) -> NDArray[np.float64]:
    """Log of realized future volatility."""
    values = rows[TARGET_COLUMN].to_numpy(dtype=np.float64)
    return np.asarray(np.log(values), dtype=np.float64)


def split_validation_year(
    train: pd.DataFrame, *, validation_days: int = VALIDATION_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training rows into an earlier fitting set and the final year for tuning.

    The validation rows are the latest ``validation_days`` calendar days, so
    tuning, like testing, always looks forward in time.
    """
    latest: date = max(train["trade_date"])
    cutoff = latest - timedelta(days=validation_days)
    fitting: pd.DataFrame = train[train["trade_date"] <= cutoff]
    validation: pd.DataFrame = train[train["trade_date"] > cutoff]
    return fitting, validation


@dataclass
class LogSpaceModel:
    """Fits a regressor on log features and log target, choosing settings by validation.

    Attributes:
        name: Label used in results.
        make_regressor: Builds a fresh estimator from one settings dictionary.
        settings_grid: Candidate settings; every combination is tried.
        chosen_settings: Settings with the lowest validation QLIKE after ``fit``.
    """

    name: str
    make_regressor: Callable[[dict[str, Any]], Regressor]
    settings_grid: dict[str, list[Any]]
    chosen_settings: dict[str, Any] = field(default_factory=dict[str, Any])
    regressor: Regressor | None = None
    smearing_factor: float = 1.0

    def candidate_settings(self) -> list[dict[str, Any]]:
        keys = list(self.settings_grid)
        return [
            dict(zip(keys, values, strict=True))
            for values in product(*self.settings_grid.values())
        ]

    def fit_regressor(
        self, settings: dict[str, Any], rows: pd.DataFrame
    ) -> tuple[Regressor, float]:
        """Fit one estimator and return it with its smearing factor."""
        regressor = self.make_regressor(settings)
        features, target = log_features(rows), log_target(rows)
        regressor.fit(features, target)
        residuals = target - regressor.predict(features)
        return regressor, float(np.mean(np.exp(residuals)))

    def fit(self, train: pd.DataFrame) -> None:
        labelled = train.dropna(subset=[TARGET_COLUMN])
        fitting, validation = split_validation_year(labelled)

        # Pick the settings that forecast the held-out final year best.
        best_loss = float("inf")
        for settings in self.candidate_settings():
            regressor, smearing = self.fit_regressor(settings, fitting)
            forecast = np.exp(regressor.predict(log_features(validation))) * smearing
            loss = qlike_loss(
                forecast, validation[TARGET_COLUMN].to_numpy(dtype=np.float64)
            )
            if loss < best_loss:
                best_loss, self.chosen_settings = loss, settings

        # Refit on the whole window, including the validation year.
        self.regressor, self.smearing_factor = self.fit_regressor(
            self.chosen_settings, labelled
        )

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        if self.regressor is None:
            raise RuntimeError(f"{self.name} must be fitted before predicting")
        log_forecast = self.regressor.predict(log_features(test))
        return pd.Series(np.exp(log_forecast) * self.smearing_factor, index=test.index)


def make_gradient_boosting(settings: dict[str, Any]) -> Regressor:
    """Histogram gradient boosting with fixed iterations and a fixed seed."""
    # The stubs type early_stopping as a string, but scikit-learn documents False;
    # "auto" would switch on early stopping with a random, date-mixing hold-out.
    regressor = HistGradientBoostingRegressor(
        max_iter=300,
        early_stopping=False,  # pyright: ignore[reportArgumentType]
        random_state=RANDOM_SEED,
        **settings,
    )
    # scikit-learn's estimators match the Regressor protocol at runtime.
    return cast(Regressor, regressor)


def make_mlp(settings: dict[str, Any]) -> Regressor:
    """Standardized inputs into a small multi-layer perceptron."""
    network = MLPRegressor(  # pyright: ignore[reportUnknownVariableType]
        max_iter=200, early_stopping=False, random_state=RANDOM_SEED, **settings
    )
    pipeline = make_pipeline(StandardScaler(), network)  # pyright: ignore[reportUnknownVariableType]
    return cast(Regressor, pipeline)


def gradient_boosting_model() -> LogSpaceModel:
    """Gradient boosting with a small, documented tuning grid."""
    return LogSpaceModel(
        name="Gradient boosting",
        make_regressor=make_gradient_boosting,
        settings_grid={
            "learning_rate": [0.03, 0.1],
            "max_leaf_nodes": [15, 31],
            "min_samples_leaf": [100, 400],
        },
    )


def mlp_model() -> LogSpaceModel:
    """MLP with a small, documented tuning grid."""
    return LogSpaceModel(
        name="MLP (neural network)",
        make_regressor=make_mlp,
        settings_grid={"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
    )
