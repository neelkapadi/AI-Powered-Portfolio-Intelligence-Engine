"""Fixed definitions of the measures the agent talks about.

Explanations come from here rather than from the model's general knowledge,
so a term means the same thing every time and matches how this project
computes it.
"""

from portfolio_intel.insights.health_score import COMPONENT_WEIGHTS

GLOSSARY: dict[str, str] = {
    "health score": (
        "A 0-100 score from 14 criteria in five weighted components ("
        + ", ".join(f"{c.value.lower()} {w:.0%}" for c, w in COMPONENT_WEIGHTS.items())
        + "). Each criterion scores 100 at a stated good threshold and 0 at a "
        "poor one, linearly in between."
    ),
    "xirr": (
        "The annual return on your own money, taking into account when each "
        "purchase was made (money-weighted)."
    ),
    "time-weighted return": (
        "The annual return of the holdings themselves, ignoring when money was "
        "added; it is what a fund's published return measures."
    ),
    "volatility": (
        "How much returns swing, as an annualized standard deviation. Higher "
        "volatility means larger ups and downs."
    ),
    "forecast volatility": (
        "Next month's expected volatility from the HAR model, which forecasts "
        "from the last week's, month's and quarter's realized volatility."
    ),
    "value at risk": (
        "VaR: a loss that is exceeded only rarely. A 95% one-month VaR of 6% "
        "means a loss above 6% is expected in about one month in twenty."
    ),
    "expected shortfall": (
        "CVaR: the average loss in the months that are worse than the VaR."
    ),
    "sharpe ratio": (
        "Return above the risk-free rate per unit of volatility. Higher is better."
    ),
    "sortino ratio": ("Like the Sharpe ratio, but counts only downside volatility."),
    "beta": (
        "How much the portfolio moves when the benchmark moves 1%. Above 1 means "
        "larger swings than the market."
    ),
    "alpha": ("Annual return beyond what beta and the benchmark's return explain."),
    "capture ratio": (
        "Up capture: portfolio return on the benchmark's rising days relative to "
        "the benchmark. Down capture: the same on falling days; below 1 means "
        "smaller losses than the benchmark."
    ),
    "look-through": (
        "Counting the stocks inside mutual funds as well as those held directly, "
        "so a bank held directly and through funds is counted once, in full."
    ),
    "effective holdings": (
        "How many equal-sized holdings would give the same concentration. "
        "Ten holdings with one very large one may behave like three."
    ),
    "independent bets": (
        "Groups of holdings whose returns move together (average correlation 0.6 "
        "or more). Holdings in one group diversify each other little."
    ),
    "risk contribution": (
        "Each holding's share of the portfolio's total variance. A volatile "
        "holding can carry a far larger share of risk than of money."
    ),
    "fund overlap": (
        "The share of assets two funds hold in common: the smaller weight of "
        "each shared stock, added up."
    ),
    "stress test": (
        "Today's holdings replayed through a past crisis, or through a "
        "hypothetical fall in the market or in one sector."
    ),
    "equal risk contribution": (
        "Weights at which every holding contributes the same share of risk, "
        "within the holding and sector limits."
    ),
    "minimum variance": (
        "The weights with the lowest forecast volatility within the limits; it "
        "tends to concentrate in the calmest holdings."
    ),
    "inverse volatility": "Weights proportional to 1 / volatility of each holding.",
    "hierarchical risk parity": (
        "Groups similar holdings, then splits weight between groups in inverse "
        "proportion to their risk."
    ),
    "turnover": (
        "The share of the portfolio that would be sold (and bought) to move to "
        "new weights."
    ),
}

# Common abbreviations, so "VaR" finds "value at risk".
ABBREVIATIONS: dict[str, str] = {
    "var": "value at risk",
    "cvar": "expected shortfall",
    "es": "expected shortfall",
    "erc": "equal risk contribution",
    "risk parity": "equal risk contribution",
    "hrp": "hierarchical risk parity",
    "twr": "time-weighted return",
    "cagr": "time-weighted return",
    "har": "forecast volatility",
}
