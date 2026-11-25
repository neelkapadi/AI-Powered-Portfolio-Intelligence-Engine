# AI-Powered Portfolio Intelligence Engine

Proof of concept for analysing Indian stock and mutual fund portfolios: portfolio
health, hidden risks, benchmark comparison, volatility forecasting and explainable
insights. Built as a candidate POC for possible integration into Arihant Plus.

> **Disclaimer:** This project produces analytics for education and decision
> support. It is not investment advice.

## Status

Work is delivered in parts, one pull request per part.

| Part | Scope | Status |
| ---- | ----- | ------ |
| 0 | Project setup and engineering standards | In review |
| 1 | Data layer | Planned |
| 2 | Exploratory data analysis | Planned |
| 3 | Analytics engine | Planned |
| 4 | Volatility forecasting | Planned |
| 5 | Hidden risk and simulation | Planned |
| 6 | Portfolio optimization | Planned |
| 7 | Health score and insights | Planned |
| 8 | Conversational agent | Planned |
| 9 | API, dashboard and delivery | Planned |

## Development

Requirements: [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and the
locked dependencies.

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

Engineering standards, including the project-specific exceptions, are in
[AGENTS.md](AGENTS.md).
