"""One rendering function per dashboard tab, each drawing one API response.

Weights and returns arrive as fractions and are shown as percentages; money
arrives as exact decimals and is shown to the rupee.
"""

from collections.abc import Mapping
from decimal import Decimal

import pandas as pd
import streamlit as st
from streamlit.elements.lib.column_types import ColumnConfig

from portfolio_intel.api import schemas
from portfolio_intel.dashboard.client import ApiClient, ApiError

SEVERITY_ICONS = {"HIGH": "🔴", "MEDIUM": "🟠", "LOW": "🟡", "INFO": "🔵"}

PERCENT = st.column_config.NumberColumn(format="percent")
LOOK_THROUGH_CHART_LINES = 12
# None shows everything since the first purchase.
CHART_PERIODS: dict[str, pd.DateOffset | None] = {
    "1 month": pd.DateOffset(months=1),
    "3 months": pd.DateOffset(months=3),
    "1 year": pd.DateOffset(years=1),
    "3 years": pd.DateOffset(years=3),
    "Since first purchase": None,
}


def rupees(amount: Decimal) -> str:
    """A money amount to the nearest rupee, e.g. Rs 1,176,641."""
    return f"Rs {amount:,.0f}"


def show_table(
    data: pd.DataFrame,
    *,
    column_config: Mapping[str, ColumnConfig] | None = None,
    hide_index: bool = False,
) -> None:
    """A table. Streamlit's ``dataframe`` is only partly typed (section 11.2)."""
    st.dataframe(  # pyright: ignore[reportUnknownMemberType]
        data, hide_index=hide_index, column_config=column_config
    )


def show_bars(
    data: pd.DataFrame | pd.Series,
    *,
    horizontal: bool = False,
    stack: bool | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
) -> None:
    """A bar chart in the data's own order (the API sends largest first).

    Streamlit's ``bar_chart`` is only partly typed (AGENTS.md section 11.2).
    """
    st.bar_chart(  # pyright: ignore[reportUnknownMemberType]
        data,
        horizontal=horizontal,
        sort=False,
        stack=stack,
        x_label=x_label,
        y_label=y_label,
    )


def show_api_error(error: ApiError) -> None:
    """Explain a refused request, listing any data problems."""
    st.error(error.detail)
    for problem in error.problems:
        st.markdown(f"- {problem}")


def render_overview(report: schemas.PortfolioReport) -> None:
    """Value, returns, holdings and true exposures."""
    columns = st.columns(4)
    columns[0].metric("Market value", rupees(report.market_value_inr))
    columns[1].metric("Amount invested", rupees(report.cost_basis_inr))
    columns[2].metric("Unrealised gain", rupees(report.unrealized_gain_inr))
    columns[3].metric("XIRR", f"{report.xirr:.1%}")
    columns = st.columns(4)
    columns[0].metric("Time-weighted return", f"{report.time_weighted_cagr:.1%} a year")
    columns[1].metric("Volatility", f"{report.annualized_volatility:.1%} a year")
    columns[2].metric("Sharpe ratio", f"{report.sharpe_ratio:.2f}")
    columns[3].metric("Max drawdown", f"{report.max_drawdown:.1%}")

    if report.undisclosed_funds:
        st.info(
            "Holdings are not on file for "
            + ", ".join(report.undisclosed_funds)
            + ", so these funds are not looked through."
        )

    st.subheader("Holdings: share of money and share of risk")
    holdings = pd.DataFrame(
        [
            {
                "Holding": h.name,
                "Type": h.asset_type,
                "Value": rupees(h.market_value_inr),
                "Gain": rupees(h.unrealized_gain_inr),
                "Share of money": h.weight,
                "Share of risk": h.risk_share,
            }
            for h in report.holdings
        ]
    )
    show_table(
        holdings,
        hide_index=True,
        column_config={"Share of money": PERCENT, "Share of risk": PERCENT},
    )

    left, right = st.columns(2)
    with left:
        st.subheader("True exposure after looking through funds")
        exposures = pd.DataFrame(
            {
                "Directly": [e.direct_weight * 100 for e in report.look_through],
                "Through funds": [
                    e.via_funds_weight * 100 for e in report.look_through
                ],
            },
            index=[e.name for e in report.look_through],
        ).head(LOOK_THROUGH_CHART_LINES)
        show_bars(exposures, horizontal=True, y_label="% of portfolio")
    with right:
        st.subheader("Sectors after looking through funds")
        sectors = pd.Series(report.sector_weights).mul(100).rename("% of portfolio")
        show_bars(sectors, horizontal=True)

    st.subheader("Holdings that move together (independent bets)")
    names = {h.identifier: h.name for h in report.holdings}
    for group in report.independent_bets:
        st.markdown(f"- {', '.join(names.get(i, i) for i in group)}")
    if report.fund_overlaps:
        st.subheader("Fund overlap")
        show_table(
            pd.DataFrame([o.model_dump() for o in report.fund_overlaps]),
            hide_index=True,
            column_config={"overlap": PERCENT},
        )


def render_performance(performance: schemas.PerformanceHistory) -> None:
    """Growth against the benchmarks over a chosen period, and recent returns."""
    growth = pd.DataFrame(performance.growth, index=pd.to_datetime(performance.dates))
    period = st.radio(
        "Period", list(CHART_PERIODS), index=len(CHART_PERIODS) - 1, horizontal=True
    )
    offset = CHART_PERIODS[period]

    # Restart every line at 0% on the period's first day, so the lines compare fairly.
    shown = growth
    if offset is not None:
        shown = growth.loc[growth.index[-1] - offset :]
    cumulative = (shown / shown.iloc[0] - 1) * 100
    st.line_chart(  # pyright: ignore[reportUnknownMemberType]
        cumulative, x_label="Date", y_label="% return since start of period"
    )
    st.caption(
        "The portfolio line uses time-weighted returns, so money added by later "
        "purchases is not counted as gain. Nifty 50 and Nifty 500 are NSE price "
        "indices, which leave out dividends."
    )

    st.subheader("Returns over recent periods")
    returns = pd.DataFrame(
        [
            {"Line": line.name, "Type": line.kind.capitalize(), **line.returns}
            for line in performance.trailing_returns
        ]
    )
    periods = list(performance.trailing_returns[0].returns)
    show_table(
        returns,
        hide_index=True,
        column_config={label: PERCENT for label in periods},
    )
    st.caption(
        "A holding's return is its own price or NAV change, whether or not it was "
        "held for the whole period. Blank means the history is shorter."
    )


def render_health(health: schemas.HealthReport) -> None:
    """Score, its components and the insights behind it."""
    left, right = st.columns([1, 2])
    with left:
        st.metric("Health score", f"{health.total:.0f} / 100", health.band)
    with right:
        components = pd.Series(
            {c.component: c.score for c in health.components}, name="score"
        )
        show_bars(components, horizontal=True, x_label="score out of 100")

    st.subheader("Insights")
    for insight in health.insights:
        icon = SEVERITY_ICONS.get(insight.severity, "")
        st.markdown(
            f"{icon} **{insight.title}.** {insight.detail}  \n*{insight.action}*"
        )

    st.subheader(f"Summary ({insight_source(health)})")
    st.write(health.summary.text)

    with st.expander("How the score is built"):
        for component in health.components:
            st.markdown(
                f"**{component.component}** {component.score:.0f}/100 "
                f"(weight {component.weight:.0%})"
            )
            show_table(
                pd.DataFrame([k.model_dump() for k in component.criteria]),
                hide_index=True,
            )


def insight_source(health: schemas.HealthReport) -> str:
    """Who wrote the summary, in plain words."""
    return (
        "written by the language model"
        if health.summary.source == "language model"
        else "template"
    )


def render_risk(risk: schemas.RiskReport) -> None:
    """Next month's risk and how today's holdings fare in past crises."""
    tail = risk.tail_risk
    columns = st.columns(4)
    columns[0].metric("Forecast volatility", f"{risk.forecast_volatility:.1%} a year")
    if tail is not None:
        columns[1].metric("Bad month (95% VaR)", f"-{tail.value_at_risk_95:.1%}")
        columns[2].metric(
            "Worst 1% of months (99% CVaR)", f"-{tail.expected_shortfall_99:.1%}"
        )
        columns[3].metric(
            "Chance of losing over 10%", f"{tail.probability_large_loss:.1%}"
        )
    else:
        columns[1].caption("Too little common history to simulate next month's loss.")

    st.subheader("Stress tests on today's holdings")
    stress = pd.DataFrame(
        {
            "This portfolio": [s.portfolio_return * 100 for s in risk.stress_tests],
            "Nifty 50": [
                None if s.market_return is None else s.market_return * 100
                for s in risk.stress_tests
            ],
        },
        index=[s.scenario for s in risk.stress_tests],
    )
    show_bars(stress, horizontal=True, stack=False, x_label="% return")

    st.subheader("Forecast volatility of each holding")
    show_table(
        pd.Series(risk.holding_forecast_volatility, name="Forecast volatility")
        .sort_values(ascending=False)
        .to_frame(),
        column_config={"Forecast volatility": PERCENT},
    )


def render_reallocation(reallocation: schemas.Reallocation) -> None:
    """The current weights against four risk-based reweightings."""
    st.caption(
        f"Same holdings only. Limits: {reallocation.holding_cap:.0%} per holding, "
        f"{reallocation.sector_cap:.0%} per sector"
        + (
            f" (raised from {reallocation.preferred_sector_cap:.0%} because the "
            "holdings cannot spread further)"
            if reallocation.sector_cap > reallocation.preferred_sector_cap
            else ""
        )
    )
    comparison = pd.DataFrame(
        [
            {
                "Method": a.method,
                "Forecast volatility": a.forecast_volatility,
                "95% VaR": a.value_at_risk_95,
                "Largest sector": a.largest_sector_weight,
                "Effective holdings": round(a.effective_holdings, 1),
                "Largest group moving together": a.largest_bet_weight,
                "Turnover": a.turnover,
                "Limits broken": "; ".join(a.limit_breaches),
            }
            for a in reallocation.allocations
        ]
    )
    percent_columns = [
        "Forecast volatility",
        "95% VaR",
        "Largest sector",
        "Largest group moving together",
        "Turnover",
    ]
    show_table(
        comparison,
        hide_index=True,
        column_config={name: PERCENT for name in percent_columns},
    )

    st.subheader("Weights by method")
    weights = pd.DataFrame({a.method: a.weights for a in reallocation.allocations}).mul(
        100
    )
    show_bars(weights, stack=False, y_label="% of portfolio")
    st.caption(reallocation.disclaimer + " Taxes and trading costs are not included.")


def render_what_if(
    client: ApiClient, portfolio_id: str, report: schemas.PortfolioReport
) -> None:
    """Move part of the portfolio between two holdings and compare."""
    names = {h.name: h.identifier for h in report.holdings}
    weights = {h.identifier: h.weight for h in report.holdings}
    left, right = st.columns(2)
    source_name = left.selectbox("Move from", list(names), key="what_if_from")
    target_name = right.selectbox(
        "Move to", list(names), index=min(1, len(names) - 1), key="what_if_to"
    )
    source = names[str(source_name)]
    maximum = round(weights[source] * 100, 1)
    points = st.slider(
        "Share of the whole portfolio to move (%)",
        min_value=0.0,
        max_value=max(maximum, 0.1),
        value=min(5.0, maximum),
        step=0.1,
    )
    if not st.button("Compare", type="primary"):
        return
    try:
        result = client.what_if(
            portfolio_id,
            from_holding=source,
            to_holding=names[str(target_name)],
            points=points,
        )
    except ApiError as error:
        show_api_error(error)
        return

    st.write(f"Moving about Rs {result.amount_inr_estimate:,.0f}:")
    rows = {
        "Forecast volatility": (
            result.now.forecast_volatility,
            result.after.forecast_volatility,
        ),
        "95% VaR": (result.now.value_at_risk_95, result.after.value_at_risk_95),
        "Largest sector": (
            result.now.largest_sector_weight,
            result.after.largest_sector_weight,
        ),
        "Largest group moving together": (
            result.now.largest_bet_weight,
            result.after.largest_bet_weight,
        ),
    }
    show_table(
        pd.DataFrame(rows, index=["Now", "After"]).T,
        column_config={"Now": PERCENT, "After": PERCENT},
    )
    st.caption(result.disclaimer)


def render_chat(client: ApiClient, portfolio_id: str, *, available: bool) -> None:
    """A conversation with the portfolio assistant."""
    if not available:
        st.info("Chat needs GROQ_API_KEY to be set where the API runs.")
        return
    history_key = f"chat_{portfolio_id}"
    history: list[tuple[str, str]] = st.session_state.setdefault(history_key, [])
    for role, message in history:
        st.chat_message(role).write(message)

    question = st.chat_input("Ask about this portfolio")
    if not question:
        return
    st.chat_message("user").write(question)
    try:
        with st.spinner("Thinking..."):
            answer = client.chat(portfolio_id, question).answer
    except ApiError as error:
        show_api_error(error)
        return
    st.chat_message("assistant").write(answer)
    history.extend([("user", question), ("assistant", answer)])
