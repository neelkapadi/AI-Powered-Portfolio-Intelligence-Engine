"""The FastAPI application: the service, its endpoints and error responses.

This is a local proof of concept with no authentication. A production
deployment must add authentication, check that each user may only see their
own portfolios, and limit request rates before exposing it.
"""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from portfolio_intel.api.routes import router
from portfolio_intel.api.service import (
    ChatUnavailableError,
    PortfolioDataError,
    PortfolioNotFoundError,
    PortfolioService,
    sample_portfolio_paths,
)
from portfolio_intel.portfolio import PortfolioValidationError


async def not_found(request: Request, exc: Exception) -> JSONResponse:
    """404 for an unknown portfolio id or sample name."""
    return JSONResponse(status_code=404, content={"detail": "Portfolio not found"})


async def invalid_portfolio(request: Request, exc: Exception) -> JSONResponse:
    """422 naming the first invalid row or missing column."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


async def missing_data(request: Request, exc: Exception) -> JSONResponse:
    """422 listing every data problem that prevents analysis."""
    problems = exc.problems if isinstance(exc, PortfolioDataError) else []
    return JSONResponse(
        status_code=422, content={"detail": str(exc), "problems": problems}
    )


async def chat_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """503 when no language model is configured."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def create_app(service: PortfolioService, *, sample_dir: Path) -> FastAPI:
    """Build the API around a ready ``service``."""
    app = FastAPI(
        title="Portfolio Intelligence API",
        version="0.1.0",
        description="Analytics, health score, reallocation and chat for Indian "
        "equity and mutual fund portfolios. Analytics for education and decision "
        "support, not investment advice. No authentication: local use only.",
    )
    app.state.service = service
    app.state.samples = sample_portfolio_paths(sample_dir)
    app.add_exception_handler(PortfolioNotFoundError, not_found)
    app.add_exception_handler(PortfolioValidationError, invalid_portfolio)
    app.add_exception_handler(PortfolioDataError, missing_data)
    app.add_exception_handler(ChatUnavailableError, chat_unavailable)
    app.include_router(router)
    return app
