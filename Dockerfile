# One image for both the API and the dashboard; compose.yaml runs each.
# Base images are pinned by digest so a rebuild cannot silently change them.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install the locked runtime dependencies first, so code changes reuse this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY sample_portfolios ./sample_portfolios
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev

# Run as an unprivileged user; data/ is mounted at run time (see compose.yaml).
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown -R app /app
USER app

EXPOSE 8000 8501
CMD ["python", "-m", "portfolio_intel.api", "--host", "0.0.0.0", "--port", "8000"]
