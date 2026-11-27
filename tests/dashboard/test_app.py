"""Render the dashboard script with Streamlit's app tester against the API test client."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from portfolio_intel.api.app import create_app
from portfolio_intel.dashboard.client import ApiClient
from tests.api.test_api import PORTFOLIO_CSV, make_service
from tests.dashboard.api_session import InProcessSession

APP_PATH = Path(__file__).parents[2] / "src/portfolio_intel/dashboard/app.py"
TIMEOUT_SECONDS = 60


@pytest.fixture
def api(tmp_path: Path) -> Iterator[ApiClient]:
    (tmp_path / "demo.csv").write_text(PORTFOLIO_CSV, encoding="utf-8")
    app = create_app(make_service(tmp_path), sample_dir=tmp_path)
    with TestClient(app) as test_client:
        yield ApiClient(InProcessSession(test_client), "http://testserver")


def dashboard(client: ApiClient, portfolio_id: str | None = None) -> AppTest:
    """The dashboard with ``client`` in place of a real connection."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_SECONDS)
    app.session_state["api_client"] = client
    if portfolio_id is not None:
        app.session_state["portfolio_id"] = portfolio_id
    return app


def test_without_a_portfolio_the_user_is_asked_to_choose(api: ApiClient) -> None:
    app = dashboard(api).run()

    assert not app.exception
    assert "Choose a sample portfolio" in app.info[0].value


def test_every_tab_renders_for_a_portfolio(api: ApiClient) -> None:
    portfolio_id = api.load_sample("demo").id

    app = dashboard(api, portfolio_id).run()

    assert not app.exception
    assert app.header[0].value.startswith("demo")
    labels = [metric.label for metric in app.metric]
    assert {"Market value", "Health score", "Forecast volatility"} <= set(labels)
    assert "Returns over recent periods" in [s.value for s in app.subheader]
    # Chat is off because the API has no language model.
    assert any("GROQ_API_KEY" in box.value for box in app.info)


def test_what_if_compare_shows_the_result(api: ApiClient) -> None:
    portfolio_id = api.load_sample("demo").id
    app = dashboard(api, portfolio_id).run()

    compare = next(button for button in app.button if button.label == "Compare")
    app = compare.click().run()

    assert not app.exception
    assert any(text.value.startswith("Moving about Rs") for text in app.markdown)


def test_choosing_a_shorter_period_redraws_the_performance_chart(
    api: ApiClient,
) -> None:
    portfolio_id = api.load_sample("demo").id
    app = dashboard(api, portfolio_id).run()

    period = next(r for r in app.radio if r.label == "Period")
    app = period.set_value("1 month").run()

    assert not app.exception
    assert next(r for r in app.radio if r.label == "Period").value == "1 month"


def test_sample_button_analyses_and_shows_the_portfolio(api: ApiClient) -> None:
    app = dashboard(api).run()

    analyse = next(b for b in app.sidebar.button if b.label == "Analyse sample")
    app = analyse.click().run()

    assert not app.exception
    assert isinstance(app.session_state["portfolio_id"], str)
    assert app.header[0].value.startswith("demo")


class UnreachableSession:
    def get(self, url: str, *, timeout: float) -> object:
        raise requests.ConnectionError("refused")

    def post(self, url: str, *, timeout: float, **kwargs: object) -> object:
        raise requests.ConnectionError("refused")


def test_unreachable_api_is_explained() -> None:
    client = ApiClient(UnreachableSession(), "http://127.0.0.1:9")  # pyright: ignore[reportArgumentType]

    app = dashboard(client).run()

    assert not app.exception
    assert "not reachable" in app.error[0].value
