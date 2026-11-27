from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from portfolio_intel.analytics.portfolio_analysis import build_market_data
from portfolio_intel.analytics.portfolio_files import AnalysisInputs
from portfolio_intel.api.app import create_app
from portfolio_intel.api.routes import MAX_UPLOAD_BYTES
from portfolio_intel.api.service import PortfolioService
from portfolio_intel.forecasting.baselines import HarModel
from portfolio_intel.forecasting.portfolio_forecast import (
    HoldingVolatilityModels,
    return_panel,
)
from portfolio_intel.insights.language_model import ChatModel
from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from portfolio_intel.market_data.nav import NavHistory
from portfolio_intel.market_data.pipeline import DataPaths, MissingSourceFileError
from tests.analytics.test_portfolio_analysis import (
    AS_OF,
    BONUS_DAY,
    make_lots,
    make_tables,
)
from tests.chat.test_agent import ScriptedModel, text

ABC_ISIN = "INE000A01011"
FUND_CODE = "120716"
HEADER = "asset_type,identifier,quantity,purchase_price_inr,purchase_date\n"
PORTFOLIO_CSV = (
    HEADER
    + "EQUITY,ABC,20,50,2024-01-01\n"
    + f"MUTUAL_FUND,{FUND_CODE},10.5,100,2024-01-01\n"
)


def make_service(
    tmp_path: Path, *, chat_model: ChatModel | None = None, disclosed: bool = True
) -> PortfolioService:
    """A service over the synthetic stock ABC and one fund."""
    price_table, index_table, fund = make_tables()
    actions = [CorporateAction("ABC", BONUS_DAY, ActionKind.BONUS, Fraction(1, 2))]
    market_data = build_market_data(
        make_lots(),
        price_table=price_table,
        index_table=index_table,
        corporate_actions=actions,
        nav_histories={FUND_CODE: fund},
        as_of=AS_OF,
    )
    har = HarModel()
    har.fit(return_panel(market_data.prices))
    inputs = AnalysisInputs(
        paths=DataPaths(tmp_path),
        price_table=price_table,
        index_table=index_table,
        corporate_actions=actions,
        fund_holdings=pd.DataFrame(
            {
                "scheme_code": [FUND_CODE if disclosed else "999999"],
                "isin": [ABC_ISIN],
                "weight": [0.60],
            }
        ),
        isin_symbols={ABC_ISIN: "ABC"},
        industries={"ABC": "Information Technology"},
        volatility_models=HoldingVolatilityModels(stocks=har, funds=har),
    )

    def nav_source(code: str) -> NavHistory:
        if code != FUND_CODE:
            raise MissingSourceFileError(f"NAV history for {code} not downloaded")
        return fund

    return PortfolioService(
        inputs,
        nav_source=nav_source,
        fund_names={FUND_CODE: "UTI Nifty 50 Index Fund"},
        as_of=AS_OF,
        summary_model=None,
        chat_model=chat_model,
    )


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    (tmp_path / "demo.csv").write_text(PORTFOLIO_CSV, encoding="utf-8")
    app = create_app(make_service(tmp_path), sample_dir=tmp_path)
    with TestClient(app) as test_client:
        yield test_client


def upload(client: TestClient, csv_text: str, filename: str = "mine.csv") -> object:
    response = client.post(
        "/portfolios", files={"file": (filename, csv_text.encode(), "text/csv")}
    )
    return response


def test_status_reports_data_date_and_no_chat(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["data_as_of"] == AS_OF.isoformat()
    assert body["chat_available"] is False


def test_uploaded_portfolio_can_be_read_back(client: TestClient) -> None:
    created = client.post(
        "/portfolios", files={"file": ("my holdings!.csv", PORTFOLIO_CSV, "text/csv")}
    )
    portfolio_id = created.json()["id"]

    report = client.get(f"/portfolios/{portfolio_id}").json()

    assert created.status_code == 201
    assert created.json()["name"] == "my_holdings"
    assert len(report["holdings"]) == 2
    assert sum(h["weight"] for h in report["holdings"]) == pytest.approx(1.0)
    # Money is sent as an exact decimal string, never a binary float.
    assert isinstance(report["market_value_inr"], str)


def test_every_view_of_a_sample_is_served(client: TestClient) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    health = client.get(f"/portfolios/{portfolio_id}/health").json()
    risk = client.get(f"/portfolios/{portfolio_id}/risk").json()
    reallocation = client.get(f"/portfolios/{portfolio_id}/reallocation").json()

    assert 0 <= health["total"] <= 100
    assert health["summary"]["source"] == "template"
    assert health["disclaimer"].endswith("not investment advice.")
    assert set(risk["holding_forecast_volatility"]) == {"ABC", FUND_CODE}
    assert [a["method"] for a in reallocation["allocations"]][0] == "Current weights"


def test_performance_compares_growth_with_both_benchmarks(client: TestClient) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    body = client.get(f"/portfolios/{portfolio_id}/performance").json()

    assert set(body["growth"]) == {"Portfolio", "Nifty 50", "Nifty 500"}
    # Every line is worth one rupee on the first day.
    assert [line[0] for line in body["growth"].values()] == [1.0, 1.0, 1.0]
    assert all(len(line) == len(body["dates"]) for line in body["growth"].values())
    kinds = [line["kind"] for line in body["trailing_returns"]]
    assert kinds == ["portfolio", "benchmark", "benchmark", "holding", "holding"]
    holding_names = {line["name"] for line in body["trailing_returns"][3:]}
    assert holding_names == {"ABC", "UTI Nifty 50 Index Fund"}


def test_what_if_moves_the_requested_share(client: TestClient) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    result = client.post(
        f"/portfolios/{portfolio_id}/what-if",
        json={"from_holding": "ABC", "to_holding": FUND_CODE, "percentage_points": 10},
    ).json()

    assert result["after"]["weights"]["ABC"] == pytest.approx(
        result["now"]["weights"]["ABC"] - 0.10
    )
    assert result["after"]["turnover"] == pytest.approx(0.10)


@pytest.mark.parametrize(
    "request_body",
    [
        {"from_holding": "ABC", "to_holding": FUND_CODE, "percentage_points": 99},
        {"from_holding": "ABC", "to_holding": "ABC", "percentage_points": 5},
        {"from_holding": "XYZ", "to_holding": FUND_CODE, "percentage_points": 5},
        {"from_holding": "ABC", "to_holding": FUND_CODE, "percentage_points": -5},
    ],
)
def test_impossible_what_if_is_rejected(
    client: TestClient, request_body: dict[str, object]
) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    response = client.post(f"/portfolios/{portfolio_id}/what-if", json=request_body)

    assert response.status_code == 422


def test_csv_without_a_required_column_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/portfolios",
        files={"file": ("bad.csv", "identifier,quantity\nABC,5\n", "text/csv")},
    )

    assert response.status_code == 422
    assert "missing columns" in response.json()["detail"]


def test_unknown_stock_and_fund_are_listed_as_problems(client: TestClient) -> None:
    csv_text = (
        HEADER
        + "EQUITY,NOSUCH,5,100,2024-01-01\n"
        + "MUTUAL_FUND,100001,5,100,2024-01-01\n"
    )

    response = client.post(
        "/portfolios", files={"file": ("x.csv", csv_text, "text/csv")}
    )

    problems = response.json()["problems"]
    assert response.status_code == 422
    assert any("NOSUCH" in problem for problem in problems)
    assert any("100001" in problem for problem in problems)


def test_oversized_and_non_text_uploads_are_rejected(client: TestClient) -> None:
    too_big = client.post(
        "/portfolios",
        files={"file": ("big.csv", b"x" * (MAX_UPLOAD_BYTES + 1), "text/csv")},
    )
    binary = client.post(
        "/portfolios", files={"file": ("bin.csv", b"\xff\xfe\x00\x81", "text/csv")}
    )

    assert too_big.status_code == 413
    assert binary.status_code == 422


def test_unknown_portfolio_and_sample_give_404(client: TestClient) -> None:
    assert client.get("/portfolios/unknown").status_code == 404
    assert client.post("/portfolios/samples/missing").status_code == 404


def test_deleted_portfolio_is_gone(client: TestClient) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    deleted = client.delete(f"/portfolios/{portfolio_id}")

    assert deleted.status_code == 204
    assert client.get(f"/portfolios/{portfolio_id}").status_code == 404


def test_chat_without_a_model_is_unavailable(client: TestClient) -> None:
    portfolio_id = client.post("/portfolios/samples/demo").json()["id"]

    response = client.post(f"/portfolios/{portfolio_id}/chat", json={"question": "Hi"})

    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_chat_with_a_model_answers(tmp_path: Path) -> None:
    (tmp_path / "demo.csv").write_text(PORTFOLIO_CSV, encoding="utf-8")
    model = ScriptedModel([text("I can explain your holdings.")])
    app = create_app(make_service(tmp_path, chat_model=model), sample_dir=tmp_path)

    with TestClient(app) as test_client:
        portfolio_id = test_client.post("/portfolios/samples/demo").json()["id"]
        response = test_client.post(
            f"/portfolios/{portfolio_id}/chat", json={"question": "What can you do?"}
        )

    assert response.status_code == 200
    assert response.json()["answer"].startswith("I can explain your holdings.")


def test_fund_without_disclosure_is_analysed_and_flagged(tmp_path: Path) -> None:
    (tmp_path / "demo.csv").write_text(PORTFOLIO_CSV, encoding="utf-8")
    app = create_app(make_service(tmp_path, disclosed=False), sample_dir=tmp_path)

    with TestClient(app) as test_client:
        created = test_client.post("/portfolios/samples/demo").json()
        health = test_client.get(f"/portfolios/{created['id']}/health").json()

    assert created["undisclosed_funds"] == [FUND_CODE]
    assert any(
        i["title"].startswith("Holdings are not on file") for i in health["insights"]
    )
