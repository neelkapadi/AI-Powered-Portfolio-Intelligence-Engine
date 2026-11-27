"""Growth over time against the benchmarks, and returns over recent periods.

Every line starts at the first purchase: the portfolio from its time-weighted
returns, each benchmark from its close that day. Purchases therefore never
count as gains, and all lines start together. Values are float64 statistics.
"""

import pandas as pd

PORTFOLIO_LINE = "Portfolio"

TRAILING_PERIODS: dict[str, pd.DateOffset] = {
    "1 week": pd.DateOffset(weeks=1),
    "1 month": pd.DateOffset(months=1),
    "3 months": pd.DateOffset(months=3),
    "1 year": pd.DateOffset(years=1),
    "3 years": pd.DateOffset(years=3),
}


def growth_comparison(
    portfolio_growth: pd.Series, benchmark_closes: pd.DataFrame
) -> pd.DataFrame:
    """Value of one rupee in the portfolio and in each benchmark since the first purchase.

    ``portfolio_growth`` is 1.0 on its first trading day; ``benchmark_closes``
    has one column per index on the same trading calendar.

    Raises:
        ValueError: A benchmark has no close on the portfolio's first day.
    """
    start = portfolio_growth.index[0]
    closes = benchmark_closes.loc[start:]
    if closes.empty or closes.index[0] != start or closes.iloc[0].isna().any():
        raise ValueError(f"Every benchmark needs a close on {start}")

    # A day an index was not published keeps its previous close.
    rebased = (closes / closes.iloc[0]).ffill()
    growth = pd.concat([portfolio_growth.rename(PORTFOLIO_LINE), rebased], axis=1)
    return growth.loc[portfolio_growth.index]


def trailing_return(levels: pd.Series, period: pd.DateOffset) -> float | None:
    """Change from ``period`` before the latest level to the latest level.

    The starting level is the last one on or before that day, so a period
    that begins on a holiday starts from the previous close. Returns None when
    the history does not reach back that far.
    """
    available = levels.dropna()
    if available.empty:
        return None
    latest_day = pd.Timestamp(available.index[-1])
    start_day = (latest_day - period).date()
    earlier = available[available.index <= start_day]
    if earlier.empty:
        return None
    return float(available.iloc[-1] / earlier.iloc[-1] - 1)


def trailing_returns(levels: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Return of each column over each trailing period, keyed by column then period.

    For a holding the levels are its adjusted price or NAV, so its return is
    the security's own change, whether or not it was held for the whole period.
    """
    returns: dict[str, dict[str, float | None]] = {}
    for column in levels.columns:
        series = levels[column]
        returns[str(column)] = {
            label: trailing_return(series, offset)
            for label, offset in TRAILING_PERIODS.items()
        }
    return returns
