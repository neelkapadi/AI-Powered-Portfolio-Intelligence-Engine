"""The dashboard: ``streamlit run src/portfolio_intel/dashboard/app.py``.

Needs the web API running (``python -m portfolio_intel.api``). The API's
address comes from ``PORTFOLIO_API_URL`` (default http://127.0.0.1:8000).
Streamlit re-runs this script on every interaction; the chosen portfolio and
chat history live in ``st.session_state``.
"""

import os

import requests
import streamlit as st

from portfolio_intel.dashboard.client import DEFAULT_API_URL, ApiClient, ApiError
from portfolio_intel.dashboard.pages import (
    render_chat,
    render_health,
    render_overview,
    render_performance,
    render_reallocation,
    render_risk,
    render_what_if,
    show_api_error,
)
from portfolio_intel.disclaimer import DISCLAIMER

CLIENT_KEY = "api_client"
PORTFOLIO_KEY = "portfolio_id"


def api_client() -> ApiClient:
    """The client kept for this browser session (tests may place their own)."""
    if CLIENT_KEY not in st.session_state:
        base_url = os.environ.get("PORTFOLIO_API_URL", DEFAULT_API_URL)
        st.session_state[CLIENT_KEY] = ApiClient(requests.Session(), base_url)
    client: ApiClient = st.session_state[CLIENT_KEY]
    return client


def choose_portfolio(client: ApiClient) -> None:
    """Sidebar controls to analyse a sample or an uploaded portfolio."""
    st.sidebar.header("Portfolio")
    sample = st.sidebar.selectbox("Sample portfolio", client.samples())
    if st.sidebar.button("Analyse sample") and sample:
        try:
            with st.spinner("Analysing..."):
                st.session_state[PORTFOLIO_KEY] = client.load_sample(str(sample)).id
        except ApiError as error:
            show_api_error(error)

    upload = st.sidebar.file_uploader(
        "Or upload a CSV",
        type="csv",
        help="Columns: asset_type, identifier, quantity, purchase_price_inr, purchase_date",
    )
    if upload is not None and st.sidebar.button("Analyse upload"):
        try:
            with st.spinner("Analysing..."):
                created = client.upload(upload.name, upload.getvalue())
                st.session_state[PORTFOLIO_KEY] = created.id
        except ApiError as error:
            show_api_error(error)


def main() -> None:
    """Draw the whole dashboard."""
    st.set_page_config(page_title="Portfolio Intelligence", layout="wide")
    st.title("Portfolio Intelligence")
    st.caption(DISCLAIMER)

    client = api_client()
    try:
        status = client.status()
    except (ApiError, requests.RequestException):
        st.error(
            f"The API is not reachable at {client.base_url}. Start it with "
            "`python -m portfolio_intel.api`."
        )
        return
    st.sidebar.caption(
        f"Data as of {status.data_as_of:%d %b %Y}. "
        f"Chat {'on' if status.chat_available else 'off'}; "
        f"summaries by {status.summaries_by}."
    )
    choose_portfolio(client)

    portfolio_id = st.session_state.get(PORTFOLIO_KEY)
    if not isinstance(portfolio_id, str):
        st.info("Choose a sample portfolio or upload your own in the sidebar.")
        return
    try:
        report = client.report(portfolio_id)
    except ApiError:
        # The API restarted or dropped this portfolio; start again.
        del st.session_state[PORTFOLIO_KEY]
        st.warning("That portfolio is no longer loaded; please analyse it again.")
        return

    st.header(f"{report.name} (as of {report.as_of:%d %b %Y})")
    tabs = st.tabs(
        [
            "Overview",
            "Performance",
            "Health",
            "Risk",
            "Reallocation",
            "What-if",
            "Chat",
        ]
    )
    with tabs[0]:
        render_overview(report)
    with tabs[1]:
        render_performance(client.performance(portfolio_id))
    with tabs[2]:
        render_health(client.health(portfolio_id))
    with tabs[3]:
        render_risk(client.risk(portfolio_id))
    with tabs[4]:
        render_reallocation(client.reallocation(portfolio_id))
    with tabs[5]:
        render_what_if(client, portfolio_id, report)
    with tabs[6]:
        render_chat(client, portfolio_id, available=status.chat_available)


main()
