"""The HTTP endpoints. The service comes from the running app as a dependency."""

from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from portfolio_intel.api import schemas
from portfolio_intel.api.service import PortfolioNotFoundError, PortfolioService
from portfolio_intel.api.views import (
    created,
    health_view,
    performance_view,
    portfolio_name,
    report_view,
    risk_view,
)
from portfolio_intel.chat.session import InvalidMoveError
from portfolio_intel.chat.tools import ToolArgumentError, find_holding

MAX_UPLOAD_BYTES = 100_000


def service_from(request: Request) -> PortfolioService:
    """The service the running app was created with."""
    return cast(PortfolioService, request.app.state.service)


def samples_from(request: Request) -> dict[str, Path]:
    """Sample portfolio files by name, found when the app was created."""
    return cast(dict[str, Path], request.app.state.samples)


Service = Annotated[PortfolioService, Depends(service_from)]
Samples = Annotated[dict[str, Path], Depends(samples_from)]
router = APIRouter()


@router.get("/health")
def service_status(service: Service) -> schemas.ServiceStatus:
    """Whether the service is up, its data date and what is configured."""
    return schemas.ServiceStatus(
        status="ok",
        data_as_of=service.as_of,
        portfolios_loaded=len(service.portfolios),
        chat_available=service.chat_model is not None,
        summaries_by="language model" if service.summary_model else "template",
    )


@router.get("/samples")
def list_samples(samples: Samples) -> list[str]:
    """Names of the synthetic sample portfolios."""
    return list(samples)


@router.post("/portfolios/samples/{name}", status_code=status.HTTP_201_CREATED)
async def load_sample(
    name: str, samples: Samples, service: Service
) -> schemas.PortfolioCreated:
    """Analyse one of the sample portfolios."""
    path = samples.get(name)
    if path is None:
        raise PortfolioNotFoundError(name)
    text = path.read_text(encoding="utf-8")
    # Analysis is CPU-bound, so it runs in a worker thread, not the event loop.
    return created(await run_in_threadpool(service.add, name, text))


@router.post(
    "/portfolios",
    status_code=status.HTTP_201_CREATED,
    responses={413: {"model": schemas.ErrorBody}, 422: {"model": schemas.ErrorBody}},
)
async def upload(file: UploadFile, service: Service) -> schemas.PortfolioCreated:
    """Upload a portfolio CSV.

    Columns: asset_type, identifier, quantity, purchase_price_inr, purchase_date.
    """
    body = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_BYTES:,} bytes")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "File must be UTF-8 text") from exc
    name = portfolio_name(file.filename)
    return created(await run_in_threadpool(service.add, name, text))


@router.get("/portfolios/{portfolio_id}")
def get_report(portfolio_id: str, service: Service) -> schemas.PortfolioReport:
    """Valuation, returns, benchmarks, holdings and look-through."""
    return report_view(service.get(portfolio_id))


@router.delete("/portfolios/{portfolio_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_portfolio(portfolio_id: str, service: Service) -> None:
    """Forget a portfolio."""
    service.remove(portfolio_id)


@router.get("/portfolios/{portfolio_id}/performance")
def get_performance(portfolio_id: str, service: Service) -> schemas.PerformanceHistory:
    """Growth against Nifty 50 and Nifty 500, and returns over recent periods."""
    return performance_view(service.get(portfolio_id))


@router.get("/portfolios/{portfolio_id}/health")
def get_health(portfolio_id: str, service: Service) -> schemas.HealthReport:
    """Health score with components, insights and summary."""
    return health_view(service.get(portfolio_id))


@router.get("/portfolios/{portfolio_id}/risk")
def get_risk(portfolio_id: str, service: Service) -> schemas.RiskReport:
    """Forecast volatility, simulated next-month loss and stress tests."""
    return risk_view(service.get(portfolio_id))


@router.get("/portfolios/{portfolio_id}/reallocation")
def get_reallocation(portfolio_id: str, service: Service) -> schemas.Reallocation:
    """Current weights and four risk-based reweightings of the same holdings."""
    suggestions = service.get(portfolio_id).session.analytics.reallocation
    if suggestions is None:
        raise HTTPException(404, "No reallocation was computed for this portfolio")
    return schemas.Reallocation(
        holding_cap=suggestions.holding_cap,
        sector_cap=suggestions.sector_cap,
        preferred_sector_cap=suggestions.preferred_sector_cap,
        allocations=[
            schemas.Allocation.model_validate(a) for a in suggestions.allocations
        ],
    )


@router.post("/portfolios/{portfolio_id}/what-if")
def what_if(
    portfolio_id: str, body: schemas.WhatIfRequest, service: Service
) -> schemas.WhatIfResult:
    """Move part of the portfolio between two holdings and compare the measures."""
    session = service.get(portfolio_id).session
    share = body.percentage_points / 100
    try:
        source = find_holding(session, body.from_holding)
        target = find_holding(session, body.to_holding)
        now, after = session.rescore_move(source, target, share)
    except (ToolArgumentError, InvalidMoveError) as exc:
        raise HTTPException(422, str(exc)) from exc
    value = float(session.analytics.performance.market_value_inr)
    return schemas.WhatIfResult(
        amount_inr_estimate=round(share * value, -2),
        now=schemas.Allocation.model_validate(now),
        after=schemas.Allocation.model_validate(after),
    )


@router.post("/portfolios/{portfolio_id}/chat")
def chat(
    portfolio_id: str, body: schemas.ChatRequest, service: Service
) -> schemas.ChatResponse:
    """Ask the portfolio's assistant a question (needs GROQ_API_KEY)."""
    answer = service.ask(portfolio_id, body.question)
    return schemas.ChatResponse(
        answer=answer.text,
        outcome=str(answer.outcome),
        tools_used=[use.name for use in answer.tool_uses],
    )
