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
| 0 | Project setup and engineering standards | Done |
| 1 | Data layer from official NSE and AMFI sources | Done |
| 2 | Exploratory data analysis ([notebook](notebooks/01_eda.ipynb)) | Done |
| 3a | Valuation, performance, benchmarks and risk | Done |
| 3b | Concentration, fund look-through and risk contribution ([notebook](notebooks/02_portfolio_analytics.ipynb)) | Done |
| 4a | Volatility forecasting: targets, features, baselines, evaluation | In review |
| 4b | Volatility forecasting: gradient boosting, MLP, portfolio forecast | Planned |
| 5 | Hidden risk and simulation | Planned |
| 6 | Portfolio optimization | Planned |
| 7 | Health score and insights | Planned |
| 8 | Conversational agent | Planned |
| 9 | API, dashboard and delivery | Planned |

## Data sources

| Data | Source | Notes |
| ---- | ------ | ----- |
| Daily stock prices | NSE equity bhavcopy archive | Old format until 5 Jul 2024, UDiFF format from 8 Jul 2024; both parsed |
| Benchmarks and sector indices | NSE daily index closing file | Nifty 50, Nifty 500 and sector indices, with P/E, P/B and dividend yield |
| Industry of each stock | NSE Nifty 500 constituent list | Current snapshot |
| Splits and bonus issues | NSE corporate actions export | Downloaded by hand; see [data/reference/README.md](data/reference/README.md) |
| Mutual fund NAVs | AMFI data via mfapi.in | A live test checks the mirror against AMFI's official file |
| Mutual fund holdings | Each fund house's monthly portfolio disclosure | October 2026; see [data/reference/README.md](data/reference/README.md) |

Raw files are kept exactly as published under `data/raw/` and rebuilt into
Parquet tables under `data/cache/`. Neither is committed.

## Sample portfolios

Five synthetic portfolios in [sample_portfolios/](sample_portfolios/), each built
to show a different kind of risk. Holdings and dates are invented; each purchase
price is the real adjusted close or NAV on the purchase date.

| Portfolio | What it is designed to show |
| --------- | --------------------------- |
| `concentrated_it` | About 60% in IT services stocks |
| `overlapping_funds` | Large-cap funds and direct stocks holding the same companies |
| `high_beta_smallcap` | Volatile mid and small caps plus small-cap funds |
| `balanced` | A diversified control case |
| `over_diversified` | Thirty-plus large caps that behave like the index |

Portfolio CSV columns: `asset_type` (`EQUITY` or `MUTUAL_FUND`), `identifier`
(NSE symbol or AMFI scheme code), `quantity`, `purchase_price_inr`,
`purchase_date` (ISO). Quantities and prices are as held today, after any bonus
or split, matching broker holding statements.

## Getting the data

```bash
uv run python -m portfolio_intel.market_data download   # NSE files from 2019, NAVs
uv run python -m portfolio_intel.market_data build      # parse into Parquet tables
uv run python -m portfolio_intel.market_data check      # validate sample portfolios
```

The first download fetches about 4,000 daily files at a polite pace and takes
roughly an hour. It can be interrupted and restarted; cached files are skipped.
`check` needs the corporate actions export in `data/reference/`.

## Exploratory data analysis

[notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) is committed with its outputs,
so it can be read on GitHub without running it. Key findings:

- Returns have fat tails and negative skew (excess kurtosis 21.4), so later risk
  measures use historical simulation and CVaR rather than a normal model.
- Prices are non-stationary and returns stationary (ADF and KPSS agree), so all
  models use returns.
- Volatility clusters (ARCH-LM p < 0.001) and India VIX predicts next month's
  volatility, so Part 4 forecasts volatility rather than price.
- Average stock correlation rises from about 0.2 in calm years to 0.58 in the
  COVID crash, so diversification is measured by clusters and stress-tested.

To re-run it after building the data:

```bash
uv sync --group notebook
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

## Portfolio analytics

```bash
uv run python -m portfolio_intel.analytics sample_portfolios/balanced.csv
```

For each portfolio this prints:

- **Valuation** in exact rupees: market value, amount invested, unrealised gain.
- **Returns:** XIRR (the investor's money-weighted return) and the
  time-weighted CAGR (the holdings' own return, with purchases treated as cash
  flows, not gains). A large gap between them means timing mattered.
- **Risk:** volatility, maximum drawdown and recovery, Sharpe and Sortino, and
  1-day historical VaR and CVaR at 95%. The risk-free rate is a stated 6%,
  adjustable with `--risk-free-rate`.
- **Benchmarks:** beta, alpha, R-squared, tracking error and up/down capture
  against the Nifty 50 and Nifty 500. The primary benchmark is the one with the
  higher R-squared.
- **Hidden risks:** concentration (HHI and effective number of holdings),
  **fund look-through** (true exposure to each company, directly and through
  funds, from the funds' October 2026 disclosures), fund-to-fund overlap,
  look-through sector weights, **independent bets** (holdings that move
  together), and each holding's **share of risk** versus its share of money.

[notebooks/02_portfolio_analytics.ipynb](notebooks/02_portfolio_analytics.ipynb)
compares all five sample portfolios. For example, overlapping_funds has 7
holdings but only 2 independent bets, and ICICI Bank is 27% of it after
looking through the funds.

## Volatility forecasting

Part 2 showed that price direction cannot be forecast but volatility clusters,
so Part 4 forecasts each stock's **annualized volatility over the next 21
trading days**.

```bash
uv run python -m portfolio_intel.forecasting
```

- **Panel:** 45 sample-portfolio stocks x about 1,900 days (84,859 rows).
- **Features** (known at day t): realized volatility over 5/21/63 days,
  Parkinson and Garman-Klass range estimators from daily OHLC, EWMA
  volatility, the largest recent move, India VIX and Nifty 50 volatility.
- **Evaluation:** walk-forward by calendar year (test 2022-2026), training
  stopped 21 trading days before each test year so no target overlaps it.
  Scored by QLIKE, RMSE and Mincer-Zarnowitz regression.

Baseline results (out of sample, 2022-2026):

| Model | QLIKE | RMSE | MZ slope |
| ----- | ----- | ---- | -------- |
| HAR (5/21/63-day, logs) | 0.209 | 0.091 | 0.80 |
| GARCH(1,1) | 0.247 | 0.109 | 0.62 |
| EWMA (RiskMetrics) | 0.252 | 0.098 | 0.53 |
| Naive (last 21 days) | 0.324 | 0.107 | 0.43 |

## Known data limitations

- **Dividends are not added back.** Stock prices are adjusted for splits and
  bonus issues only, and the Nifty indices used as benchmarks are price indices,
  so the comparison is like-for-like price return.
- **Rights issues and demergers are not adjusted.** Their price effect is usually
  small; any one-day move above 35% that no corporate action explains stops the
  `check` command.
- **Symbol changes are not followed.** Stocks are matched by NSE symbol, so the
  sample portfolios avoid renamed or demerged companies.
- **Weekend special sessions are skipped.** Only Monday to Friday files are
  requested.
- **Industry labels are today's**, not historical.

## Development

Requirements: [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 and the
locked dependencies.

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest                  # offline tests
uv run pytest -m integration   # live checks against NSE, mfapi.in and AMFI
```

Engineering standards, including the project-specific exceptions, are in
[AGENTS.md](AGENTS.md).
