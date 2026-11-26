"""Baseline volatility forecasts every machine-learning model must beat.

Each model follows the same contract: ``fit`` on training rows of the panel,
then ``predict`` annualized volatility over the next 21 days for test rows.
``predict`` also receives ``history`` (all rows up to the end of the test
period) for models such as GARCH that run a recursion through past returns;
a forecast for day t still uses only returns up to day t.
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from arch import arch_model  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]
from numpy.typing import NDArray

from portfolio_intel.analysis.returns import TRADING_DAYS_PER_YEAR
from portfolio_intel.forecasting.dataset import HORIZON_DAYS, TARGET_COLUMN

HAR_FEATURES = ("rv_5", "rv_21", "rv_63")
# arch fits more reliably on returns in percent than in fractions.
PERCENT = 100.0


class VolatilityModel(Protocol):
    """A model that forecasts next-month volatility for rows of the panel."""

    name: str

    def fit(self, train: pd.DataFrame) -> None: ...

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series: ...


@dataclass
class NaiveModel:
    """Next month's volatility equals the last month's (21-day realized)."""

    name: str = "Naive (last 21 days)"

    def fit(self, train: pd.DataFrame) -> None:
        """Nothing to learn."""

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        return test["rv_21"]


@dataclass
class EwmaModel:
    """RiskMetrics exponentially weighted volatility (decay 0.94), held flat."""

    name: str = "EWMA (RiskMetrics)"

    def fit(self, train: pd.DataFrame) -> None:
        """Nothing to learn: the decay is fixed by convention."""

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        return test["ewma_volatility"]


@dataclass
class HarModel:
    """Regression of log future volatility on log 5-, 21- and 63-day volatility.

    A daily-data version of the HAR-RV model (Corsi, 2009): weekly, monthly and
    quarterly volatility capture short- and long-lived volatility clusters.
    Working in logs keeps forecasts positive; Duan's smearing factor corrects
    the downward bias of exponentiating a log forecast.
    """

    name: str = "HAR (5/21/63-day, logs)"
    coefficients: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    smearing_factor: float = 1.0

    @staticmethod
    def design_matrix(rows: pd.DataFrame) -> NDArray[np.float64]:
        logged = np.log(rows[list(HAR_FEATURES)].to_numpy(dtype=np.float64))
        intercept = np.ones(len(rows), dtype=np.float64)
        return np.asarray(np.column_stack([intercept, logged]), dtype=np.float64)

    def fit(self, train: pd.DataFrame) -> None:
        labelled = train.dropna(subset=[TARGET_COLUMN])
        design = self.design_matrix(labelled)
        target = np.asarray(
            np.log(labelled[TARGET_COLUMN].to_numpy(dtype=np.float64)), dtype=np.float64
        )
        # Ordinary least squares via the normal equations (four well-scaled columns).
        solution = np.linalg.solve(design.T @ design, design.T @ target)
        self.coefficients = solution
        residuals = target - design @ solution
        self.smearing_factor = float(np.mean(np.exp(residuals)))

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        log_forecast = self.design_matrix(test) @ self.coefficients
        return pd.Series(np.exp(log_forecast) * self.smearing_factor, index=test.index)


@dataclass(frozen=True)
class GarchParameters:
    """Daily GARCH(1,1) parameters for returns in percent."""

    omega: float
    alpha: float
    beta: float

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_variance(self) -> float:
        return self.omega / (1 - self.persistence)


def garch_average_variance(
    next_day_variance: NDArray[np.float64],
    parameters: GarchParameters,
    *,
    horizon_days: int,
) -> NDArray[np.float64]:
    """Mean daily variance over the next ``horizon_days`` days.

    Variance reverts geometrically to its long-run level:
    E[var_(t+h)] = V + phi^(h-1) (var_(t+1) - V), with phi = alpha + beta.
    Averaging h = 1..H gives V + (var_(t+1) - V) (1 - phi^H) / (H (1 - phi)).
    """
    phi = parameters.persistence
    reversion_weight = (1 - phi**horizon_days) / (horizon_days * (1 - phi))
    long_run = parameters.long_run_variance
    return long_run + (next_day_variance - long_run) * reversion_weight


def garch_variance_path(
    returns_percent: NDArray[np.float64], parameters: GarchParameters
) -> NDArray[np.float64]:
    """Next-day variance after each day: var_(t+1) = omega + alpha r_t² + beta var_t.

    The recursion starts from the long-run variance, so element t uses returns
    up to and including day t only.
    """
    next_day = np.empty(len(returns_percent), dtype=np.float64)
    variance = parameters.long_run_variance
    for position, daily_return in enumerate(returns_percent):
        variance = (
            parameters.omega
            + parameters.alpha * daily_return**2
            + parameters.beta * variance
        )
        next_day[position] = variance
    return next_day


def fit_garch_parameters(returns_percent: pd.Series) -> GarchParameters:
    """Estimate GARCH(1,1) parameters with zero mean by maximum likelihood (arch).

    Raises:
        ValueError: The estimate is not stationary (alpha + beta >= 1).
    """
    model = arch_model(returns_percent.to_numpy(), mean="zero", vol="garch", p=1, q=1)  # pyright: ignore[reportUnknownVariableType]
    result = model.fit(disp="off")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    params: pd.Series = result.params  # pyright: ignore[reportUnknownMemberType]
    parameters = GarchParameters(
        omega=float(params["omega"]),
        alpha=float(params["alpha[1]"]),
        beta=float(params["beta[1]"]),
    )
    if parameters.persistence >= 1:
        raise ValueError(f"Non-stationary GARCH estimate: {parameters}")
    return parameters


@dataclass
class GarchModel:
    """GARCH(1,1) fitted per stock on training returns, forecast by mean reversion."""

    name: str = "GARCH(1,1)"
    parameters: dict[str, GarchParameters] = field(
        default_factory=dict[str, GarchParameters]
    )

    def fit(self, train: pd.DataFrame) -> None:
        self.parameters = {
            str(symbol): fit_garch_parameters(rows["log_return"] * PERCENT)
            for symbol, rows in train.groupby("symbol")
        }

    def predict(self, test: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
        forecasts = pd.Series(np.nan, index=test.index, dtype="float64")
        for symbol, symbol_history in history.groupby("symbol"):
            parameters = self.parameters.get(str(symbol))
            if parameters is None:
                continue
            ordered = symbol_history.sort_values("trade_date")
            next_day = garch_variance_path(
                ordered["log_return"].to_numpy(dtype=np.float64) * PERCENT, parameters
            )
            average = garch_average_variance(
                next_day, parameters, horizon_days=HORIZON_DAYS
            )
            annualized = np.sqrt(average * TRADING_DAYS_PER_YEAR) / PERCENT
            by_row = pd.Series(annualized, index=ordered.index)
            wanted = test.index[test["symbol"] == symbol]
            forecasts.loc[wanted] = by_row.loc[wanted]
        return forecasts
