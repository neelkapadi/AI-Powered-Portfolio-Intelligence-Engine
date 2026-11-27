"""The tools the chat agent can call, each a read of one part of the analytics.

Tools return compact JSON with numbers already formatted (for example
"27.2%"), so the model copies figures instead of computing them, and the
number check can compare an answer with exactly what the tools said.

Only the what-if tool calculates anything new, and it does so with the
project's own Part 6 code. Rupee amounts are estimates at today's value,
not orders.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from portfolio_intel.analytics.concentration import UNCLASSIFIED_SECTOR
from portfolio_intel.analytics.look_through import OTHER_ASSETS, OTHER_ASSETS_NAME
from portfolio_intel.chat.glossary import ABBREVIATIONS, GLOSSARY
from portfolio_intel.chat.session import PortfolioSession
from portfolio_intel.insights.rules import rupees
from portfolio_intel.optimization.suggestions import (
    AllocationSummary,
    summarize_allocation,
)

ToolArguments = Mapping[str, object]
ToolResult = dict[str, object]
LARGEST_SECTOR_STOCKS = 5
LARGEST_EXPOSURES = 5


class ToolArgumentError(ValueError):
    """A tool was called with missing or invalid arguments."""


@dataclass(frozen=True)
class Tool:
    """One callable tool: its JSON-schema description and its implementation."""

    name: str
    description: str
    parameters: dict[str, object]
    run: Callable[[PortfolioSession, ToolArguments], ToolResult]

    def schema(self) -> dict[str, object]:
        """The tool's definition in the chat completions format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def percent(value: float) -> str:
    """A fraction as a percentage with one decimal, e.g. 27.2%.

    Values that round to zero are shown as 0.0%, never -0.0%.
    """
    if abs(value) < 0.0005:
        value = 0.0
    return f"{value:.1%}"


def exact_rupees(amount: Decimal) -> str:
    """A ledger amount to the nearest rupee, e.g. Rs 1,176,641."""
    return f"Rs {amount:,.0f}"


def text_argument(arguments: ToolArguments, key: str) -> str:
    """A required, non-empty string argument.

    Raises:
        ToolArgumentError: The argument is missing or not text.
    """
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolArgumentError(f"'{key}' must be a non-empty string")
    return value.strip()


def find_holding(session: PortfolioSession, text: str) -> str:
    """The identifier of the holding named by ``text`` (symbol, code or fund name).

    Raises:
        ToolArgumentError: No holding, or more than one, matches.
    """
    wanted = text.casefold()
    identifiers = list(session.analytics.performance.weights)
    exact = [i for i in identifiers if i.casefold() == wanted]
    if exact:
        return exact[0]
    by_name = [i for i in identifiers if wanted in session.display_name(i).casefold()]
    if len(by_name) == 1:
        return by_name[0]
    raise ToolArgumentError(
        f"'{text}' matches {len(by_name)} holdings; holdings are: "
        + ", ".join(session.display_name(i) for i in identifiers)
    )


def get_overview(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Value, returns and the health score at a glance."""
    performance = session.analytics.performance
    score = session.health.score
    return {
        "portfolio": session.name,
        "as_of": performance.as_of.isoformat(),
        "holdings": len(performance.weights),
        "market_value": exact_rupees(performance.market_value_inr),
        "amount_invested": exact_rupees(performance.cost_basis_inr),
        "unrealised_gain": exact_rupees(performance.unrealized_gain_inr),
        "xirr_per_year": percent(performance.xirr),
        "health_score": f"{score.total:.0f} out of 100 ({score.band})",
        "component_scores": {
            str(c.component): f"{c.score:.0f}" for c in score.components
        },
    }


def get_insights(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """The health score and every insight behind it, most serious first."""
    score = session.health.score
    return {
        "health_score": f"{score.total:.0f} out of 100 ({score.band})",
        "insights": [
            {
                "severity": insight.severity.name,
                "finding": insight.title,
                "detail": insight.detail,
                "possible_direction": insight.action,
            }
            for insight in session.health.insights
        ],
    }


def get_holdings(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Each holding's value, gain, share of money and share of risk."""
    weights = session.analytics.performance.weights
    risk = session.analytics.risk_contributions
    return {
        "holdings": [
            {
                "holding": session.display_name(h.identifier),
                "type": h.asset_type.value,
                "value": exact_rupees(h.market_value_inr),
                "gain": exact_rupees(h.unrealized_gain_inr),
                "share_of_money": percent(weights[h.identifier]),
                "share_of_risk": percent(risk[h.identifier]),
            }
            for h in session.analytics.performance.holdings
        ]
    }


def get_performance(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Returns, risk-adjusted returns and comparison with benchmarks."""
    performance = session.analytics.performance
    risk = performance.risk
    return {
        "xirr_per_year": percent(performance.xirr),
        "time_weighted_return_per_year": percent(performance.time_weighted_cagr),
        "since": performance.first_purchase.isoformat(),
        "volatility_per_year": percent(risk.annualized_volatility),
        "sharpe_ratio": f"{risk.sharpe_ratio:.2f}",
        "sortino_ratio": "n/a"
        if risk.sortino_ratio is None
        else f"{risk.sortino_ratio:.2f}",
        "max_drawdown": percent(risk.max_drawdown),
        "benchmarks": [
            {
                "benchmark": b.benchmark_name,
                "beta": f"{b.beta:.2f}",
                "alpha_per_year": percent(b.alpha),
                "up_capture": f"{b.up_capture:.2f}",
                "down_capture": f"{b.down_capture:.2f}",
            }
            for b in performance.benchmarks
        ],
    }


def get_exposure(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Exposure to one stock or sector, or the largest ones when no name is given."""
    analytics = session.analytics
    if (
        not isinstance(arguments.get("name"), str)
        or not str(arguments.get("name")).strip()
    ):
        return largest_exposures(session)
    name = text_argument(arguments, "name")
    wanted = name.casefold()

    stock = next(
        (e for e in analytics.look_through if e.symbol.casefold() == wanted), None
    )
    if stock is not None and stock.symbol != OTHER_ASSETS:
        result: ToolResult = {
            "stock": stock.symbol,
            "share_of_money_including_funds": percent(stock.total_weight),
            "share_of_money_held_directly": percent(stock.direct_weight),
            "share_of_money_through_funds": percent(stock.via_funds_weight),
        }
        # Risk shares exist per holding, so only the direct holding has one.
        if stock.symbol in analytics.risk_contributions:
            result["share_of_risk_of_direct_holding"] = percent(
                analytics.risk_contributions[stock.symbol]
            )
        return result

    sectors = [s for s in analytics.sector_weights if wanted in s.casefold()]
    if len(sectors) == 1:
        sector = sectors[0]
        in_sector = [
            e
            for e in analytics.look_through
            if session.industries.get(e.symbol) == sector
        ]
        return {
            "sector": sector,
            "share": percent(analytics.sector_weights[sector]),
            "largest_stocks": {
                e.symbol: percent(e.total_weight)
                for e in in_sector[:LARGEST_SECTOR_STOCKS]
            },
        }
    raise ToolArgumentError(
        f"No single stock or sector matches '{name}'. Sectors: "
        + ", ".join(
            s
            for s in analytics.sector_weights
            if s not in {OTHER_ASSETS_NAME, UNCLASSIFIED_SECTOR}
        )
    )


def largest_exposures(session: PortfolioSession) -> ToolResult:
    """The largest stocks and sectors after looking through funds."""
    analytics = session.analytics
    stocks = [e for e in analytics.look_through if e.symbol != OTHER_ASSETS]
    return {
        "largest_stocks": {
            e.symbol: f"{percent(e.total_weight)} (direct {percent(e.direct_weight)}, "
            f"through funds {percent(e.via_funds_weight)})"
            for e in stocks[:LARGEST_EXPOSURES]
        },
        "largest_sectors": {
            sector: percent(weight)
            for sector, weight in list(analytics.sector_weights.items())[
                :LARGEST_EXPOSURES
            ]
        },
    }


def get_risk(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Forecast volatility, simulated monthly losses and stress tests."""
    analytics = session.analytics
    value = float(analytics.performance.market_value_inr)
    result: ToolResult = {
        "forecast_volatility_next_month": percent(
            analytics.volatility_forecast.portfolio_volatility
        )
        if analytics.volatility_forecast
        else "n/a",
        "past_volatility_per_year": percent(
            analytics.performance.risk.annualized_volatility
        ),
        "max_drawdown": percent(analytics.performance.risk.max_drawdown),
    }
    tail = analytics.tail_risk
    if tail is not None:
        result["next_month_loss"] = {
            "var_95": f"{percent(tail.value_at_risk_95)} (about {rupees(tail.value_at_risk_95 * value)})",
            "cvar_95": percent(tail.expected_shortfall_95),
            "var_99": percent(tail.value_at_risk_99),
            "chance_of_losing_more_than_10_percent": percent(
                tail.probability_large_loss
            ),
        }
    result["stress_tests"] = [
        {
            "scenario": s.scenario,
            "portfolio_return": f"{s.portfolio_return:+.1%}",
            "nifty_50_return": "n/a"
            if s.market_return is None
            else f"{s.market_return:+.1%}",
        }
        for s in analytics.stress_tests
    ]
    return result


def describe_allocation(summary: AllocationSummary) -> ToolResult:
    """The headline measures of one set of weights."""
    return {
        "forecast_volatility": percent(summary.forecast_volatility),
        "var_95": "n/a"
        if summary.value_at_risk_95 is None
        else percent(summary.value_at_risk_95),
        "largest_sector": f"{summary.largest_sector} {percent(summary.largest_sector_weight)}",
        "effective_holdings": f"{summary.effective_holdings:.1f}",
        "largest_group_moving_together": percent(summary.largest_bet_weight),
        "turnover": percent(summary.turnover),
        "limits_broken": list(summary.limit_breaches),
    }


def get_reallocation(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Part 6 reallocations: all methods, or one method's weight changes."""
    reallocation = session.analytics.reallocation
    if reallocation is None:
        raise ToolArgumentError("No reallocation was computed for this portfolio")
    allocations = reallocation.allocations
    current = allocations[0]
    method = arguments.get("method")

    if not isinstance(method, str) or not method.strip():
        return {
            "limits": f"{percent(reallocation.holding_cap)} per holding, "
            f"{percent(reallocation.sector_cap)} per sector",
            "methods": {a.method: describe_allocation(a) for a in allocations},
        }

    matches = [
        a for a in allocations if method.strip().casefold() in a.method.casefold()
    ]
    if len(matches) != 1:
        raise ToolArgumentError(
            "Method must be one of: " + ", ".join(a.method for a in allocations)
        )
    chosen = matches[0]
    value = float(session.analytics.performance.market_value_inr)
    changes = sorted(
        current.weights,
        key=lambda i: abs(chosen.weights[i] - current.weights[i]),
        reverse=True,
    )
    return {
        "method": chosen.method,
        **describe_allocation(chosen),
        "changes": [
            {
                "holding": session.display_name(i),
                "now": percent(current.weights[i]),
                "suggested": percent(chosen.weights[i]),
                "approximate_amount": rupees(
                    (chosen.weights[i] - current.weights[i]) * value
                ),
            }
            for i in changes
        ],
    }


def what_if_move(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """Move part of the portfolio from one holding to another and re-score it."""
    source = find_holding(session, text_argument(arguments, "from_holding"))
    target = find_holding(session, text_argument(arguments, "to_holding"))
    points = arguments.get("percentage_points")
    if isinstance(points, bool) or not isinstance(points, int | float):
        raise ToolArgumentError("'percentage_points' must be a number")
    current = session.analytics.performance.weights
    share = float(points) / 100
    if source == target or not 0 < share <= current[source] + 1e-9:
        raise ToolArgumentError(
            f"Can move between 0 and {percent(current[source])} out of "
            f"{session.display_name(source)} into a different holding"
        )

    # Re-score both weightings with the Part 6 measures.
    moved = dict(current)
    moved[source] -= share
    moved[target] += share
    summaries = [
        summarize_allocation(
            label,
            weights,
            current_weights=current,
            covariance=session.covariance,
            limits=session.limits,
            bets=session.analytics.independent_bets,
            prices=session.prices,
            holding_volatility=session.holding_volatility,
        )
        for label, weights in (("now", current), ("after", moved))
    ]
    value = float(session.analytics.performance.market_value_inr)
    result: ToolResult = {
        "move": f"{percent(share)} of the portfolio (about {rupees(share * value)}) "
        f"from {session.display_name(source)} to {session.display_name(target)}"
    }
    for summary in summaries:
        state = describe_allocation(summary)
        for identifier in (source, target):
            name = session.display_name(identifier)
            state[f"{name} share of money"] = percent(summary.weights[identifier])
            state[f"{name} share of risk"] = percent(
                summary.risk_contributions[identifier]
            )
        result[summary.method] = state
    return result


def explain_metric(session: PortfolioSession, arguments: ToolArguments) -> ToolResult:
    """The project's definition of a measure."""
    term = text_argument(arguments, "term").casefold()
    term = ABBREVIATIONS.get(term, term)
    matches = [key for key in GLOSSARY if term in key or key in term]
    if not matches:
        raise ToolArgumentError("Known terms: " + ", ".join(GLOSSARY))
    return {key: GLOSSARY[key] for key in matches}


NO_PARAMETERS: dict[str, object] = {"type": "object", "properties": {}}

TOOLS: tuple[Tool, ...] = (
    Tool(
        "get_overview",
        "Portfolio value, amount invested, gain, XIRR and health score with components.",
        NO_PARAMETERS,
        get_overview,
    ),
    Tool(
        "get_insights",
        "Specific findings about the portfolio, most serious first, with possible directions.",
        NO_PARAMETERS,
        get_insights,
    ),
    Tool(
        "get_holdings",
        "Every holding with its value, gain, share of money and share of risk.",
        NO_PARAMETERS,
        get_holdings,
    ),
    Tool(
        "get_performance",
        "Returns, volatility, Sharpe and Sortino ratios, drawdown, and beta, alpha "
        "and capture ratios against Nifty 50 and Nifty 500.",
        NO_PARAMETERS,
        get_performance,
    ),
    Tool(
        "get_exposure",
        "True exposure after looking through funds: to one stock or sector if a "
        "name is given, otherwise the largest stocks and sectors.",
        {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "NSE symbol or sector name; omit for the largest",
                }
            },
        },
        get_exposure,
    ),
    Tool(
        "get_risk",
        "Next month's forecast volatility, simulated loss (VaR, CVaR) and stress tests.",
        NO_PARAMETERS,
        get_risk,
    ),
    Tool(
        "get_reallocation",
        "Risk-based reweighting of the same holdings. Without a method: a comparison "
        "of all methods. With a method: that method's weight changes.",
        {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "description": "Equal risk contribution, Minimum variance, "
                    "Inverse volatility or Hierarchical risk parity",
                }
            },
        },
        get_reallocation,
    ),
    Tool(
        "what_if_move",
        "Move a share of the portfolio from one existing holding to another and "
        "compare forecast volatility, VaR, sectors and risk shares before and after.",
        {
            "type": "object",
            "properties": {
                "from_holding": {"type": "string", "description": "Holding to reduce"},
                "to_holding": {"type": "string", "description": "Holding to increase"},
                "percentage_points": {
                    "type": "number",
                    "description": "Share of the whole portfolio to move, e.g. 5 for 5%",
                },
            },
            "required": ["from_holding", "to_holding", "percentage_points"],
        },
        what_if_move,
    ),
    Tool(
        "explain_metric",
        "The definition of a measure used in this portfolio's analytics.",
        {
            "type": "object",
            "properties": {
                "term": {"type": "string", "description": "e.g. XIRR, beta"}
            },
            "required": ["term"],
        },
        explain_metric,
    ),
)
