"""The dashboard's connection to the web API.

The dashboard uses only the API, exactly as an app such as Arihant Plus would,
so everything it shows is also available to other clients. Responses are
parsed into the API's own schema models, so client and server share one
contract and a mismatch fails loudly instead of showing wrong numbers.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from pydantic import BaseModel, ValidationError

from portfolio_intel.api import schemas

DEFAULT_API_URL = "http://127.0.0.1:8000"
# Analysing a new portfolio can take several seconds; reads are fast.
ANALYSIS_TIMEOUT_SECONDS = 120.0
READ_TIMEOUT_SECONDS = 30.0
# Chat waits for the language model, which may be rate-limited.
CHAT_TIMEOUT_SECONDS = 180.0

JsonObject = dict[str, object]


class ApiResponse(Protocol):
    """The parts of an HTTP response the client reads."""

    @property
    def status_code(self) -> int: ...

    def json(self) -> object: ...


class HttpSession(Protocol):
    """``requests.Session`` or a test client: GET and POST with timeouts."""

    def get(self, url: str, *, timeout: float) -> ApiResponse: ...

    def post(
        self,
        url: str,
        *,
        timeout: float,
        json: object = None,
        files: Mapping[str, tuple[str, bytes, str]] | None = None,
    ) -> ApiResponse: ...


class ApiError(RuntimeError):
    """The API refused a request; ``problems`` lists data issues if any."""

    def __init__(self, status_code: int, detail: str, problems: list[str]) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.problems = problems


def checked(response: ApiResponse) -> object:
    """The JSON body of a successful response.

    Raises:
        ApiError: The status is 400 or above.
    """
    body: object = response.json()
    if response.status_code < 400:
        return body
    detail = "The API could not complete the request"
    problems: list[str] = []
    if isinstance(body, dict):
        error = cast(JsonObject, body)
        message = error.get("detail")
        if isinstance(message, str):
            detail = message
        listed = error.get("problems")
        if isinstance(listed, list):
            problems = [str(p) for p in cast(list[object], listed)]
    raise ApiError(response.status_code, detail, problems)


def parsed[Model: BaseModel](body: object, model: type[Model]) -> Model:
    """A response body as one of the API's schema models.

    Raises:
        ApiError: The body does not match the schema.
    """
    try:
        return model.model_validate(body)
    except ValidationError as exc:
        raise ApiError(502, "Unexpected response from the API", []) from exc


@dataclass
class ApiClient:
    """Typed calls to each endpoint of the portfolio API."""

    session: HttpSession
    base_url: str = DEFAULT_API_URL

    def url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}{path}"

    def get(self, path: str) -> object:
        return checked(self.session.get(self.url(path), timeout=READ_TIMEOUT_SECONDS))

    def status(self) -> schemas.ServiceStatus:
        """Service status, data date and whether chat is available."""
        return parsed(self.get("/health"), schemas.ServiceStatus)

    def samples(self) -> list[str]:
        """Names of the sample portfolios."""
        body = self.get("/samples")
        if not isinstance(body, list):
            raise ApiError(502, "Unexpected response from the API", [])
        return [str(name) for name in cast(list[object], body)]

    def load_sample(self, name: str) -> schemas.PortfolioCreated:
        """Analyse a sample portfolio; returns its id and summary."""
        response = self.session.post(
            self.url(f"/portfolios/samples/{name}"), timeout=ANALYSIS_TIMEOUT_SECONDS
        )
        return parsed(checked(response), schemas.PortfolioCreated)

    def upload(self, filename: str, content: bytes) -> schemas.PortfolioCreated:
        """Upload and analyse a portfolio CSV; returns its id and summary."""
        response = self.session.post(
            self.url("/portfolios"),
            timeout=ANALYSIS_TIMEOUT_SECONDS,
            files={"file": (filename, content, "text/csv")},
        )
        return parsed(checked(response), schemas.PortfolioCreated)

    def report(self, portfolio_id: str) -> schemas.PortfolioReport:
        return parsed(self.get(f"/portfolios/{portfolio_id}"), schemas.PortfolioReport)

    def health(self, portfolio_id: str) -> schemas.HealthReport:
        return parsed(
            self.get(f"/portfolios/{portfolio_id}/health"), schemas.HealthReport
        )

    def performance(self, portfolio_id: str) -> schemas.PerformanceHistory:
        body = self.get(f"/portfolios/{portfolio_id}/performance")
        return parsed(body, schemas.PerformanceHistory)

    def risk(self, portfolio_id: str) -> schemas.RiskReport:
        return parsed(self.get(f"/portfolios/{portfolio_id}/risk"), schemas.RiskReport)

    def reallocation(self, portfolio_id: str) -> schemas.Reallocation:
        body = self.get(f"/portfolios/{portfolio_id}/reallocation")
        return parsed(body, schemas.Reallocation)

    def what_if(
        self, portfolio_id: str, *, from_holding: str, to_holding: str, points: float
    ) -> schemas.WhatIfResult:
        """Measures now and after moving ``points`` percent between two holdings."""
        response = self.session.post(
            self.url(f"/portfolios/{portfolio_id}/what-if"),
            timeout=READ_TIMEOUT_SECONDS,
            json={
                "from_holding": from_holding,
                "to_holding": to_holding,
                "percentage_points": points,
            },
        )
        return parsed(checked(response), schemas.WhatIfResult)

    def chat(self, portfolio_id: str, question: str) -> schemas.ChatResponse:
        """The assistant's answer to one question."""
        response = self.session.post(
            self.url(f"/portfolios/{portfolio_id}/chat"),
            timeout=CHAT_TIMEOUT_SECONDS,
            json={"question": question},
        )
        return parsed(checked(response), schemas.ChatResponse)
