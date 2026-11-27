from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from portfolio_intel.api.app import create_app
from portfolio_intel.dashboard.client import ApiClient, ApiError
from tests.api.test_api import FUND_CODE, PORTFOLIO_CSV, make_service
from tests.dashboard.api_session import InProcessSession

BASE_URL = "http://testserver"


@pytest.fixture
def client(tmp_path: Path) -> Iterator[ApiClient]:
    (tmp_path / "demo.csv").write_text(PORTFOLIO_CSV, encoding="utf-8")
    app = create_app(make_service(tmp_path), sample_dir=tmp_path)
    with TestClient(app) as test_client:
        yield ApiClient(InProcessSession(test_client), BASE_URL)


def test_every_endpoint_parses_into_its_schema(client: ApiClient) -> None:
    assert client.samples() == ["demo"]
    portfolio_id = client.load_sample("demo").id

    report = client.report(portfolio_id)
    health = client.health(portfolio_id)
    risk = client.risk(portfolio_id)
    reallocation = client.reallocation(portfolio_id)
    result = client.what_if(
        portfolio_id, from_holding="ABC", to_holding=FUND_CODE, points=10
    )

    assert client.status().chat_available is False
    assert len(report.holdings) == 2
    assert 0 <= health.total <= 100
    assert risk.stress_tests
    assert reallocation.allocations[0].method == "Current weights"
    assert result.after.turnover == pytest.approx(0.10)


def test_upload_problems_are_raised_with_their_list(client: ApiClient) -> None:
    csv_text = PORTFOLIO_CSV.replace("ABC", "NOSUCH")

    with pytest.raises(ApiError) as raised:
        client.upload("mine.csv", csv_text.encode())

    assert raised.value.status_code == 422
    assert any("NOSUCH" in problem for problem in raised.value.problems)


def test_chat_without_a_model_raises_service_unavailable(client: ApiClient) -> None:
    portfolio_id = client.load_sample("demo").id

    with pytest.raises(ApiError) as raised:
        client.chat(portfolio_id, "Hello?")

    assert raised.value.status_code == 503


@dataclass
class BrokenResponse:
    status_code: int = 200

    def json(self) -> object:
        return {"unexpected": True}


@dataclass
class BrokenSession:
    def get(self, url: str, *, timeout: float) -> BrokenResponse:
        return BrokenResponse()

    def post(self, url: str, *, timeout: float, **kwargs: object) -> BrokenResponse:
        return BrokenResponse()


def test_a_response_that_breaks_the_contract_is_an_error() -> None:
    client = ApiClient(BrokenSession(), BASE_URL)  # pyright: ignore[reportArgumentType]

    with pytest.raises(ApiError, match="Unexpected response"):
        client.status()
