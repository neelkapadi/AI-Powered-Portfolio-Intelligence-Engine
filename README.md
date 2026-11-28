# AI-Powered Portfolio Intelligence Engine

Analyses Indian stock and mutual fund portfolios from official NSE and AMFI
data: how healthy a portfolio is, which risks are hidden in it, how it would
behave next month and in past crises, how the same holdings could be weighted
more safely, and an assistant that explains it all in plain English. Built as
a proof of concept for possible integration into Arihant Plus.

> **Disclaimer:** This project produces analytics for education and decision
> support. It is not investment advice.

## At a glance

For each portfolio it answers:

| Question | How | Example (sample portfolio `overlapping_funds`) |
| --- | --- | --- |
| How has it done against the market? | Time-weighted growth since the first purchase beside Nifty 50 and Nifty 500; beta, alpha, capture ratios; returns over a week, month, 3 months, year and 3 years per holding | +153% since April 2019, against +121% for the Nifty 50 and +148% for the Nifty 500 |
| How healthy is it? | Explainable 0-100 score from 14 criteria | 37 out of 100, "At risk" |
| What is hidden in it? | Look-through of funds, sector weights, holdings that move together | ICICIBANK is 27.2% of the money after looking through funds; 7 holdings behave like 2 bets |
| How bad could next month be? | HAR volatility forecast and filtered historical simulation | About 7.5% (Rs 69,500) in a bad month (1 in 20) |
| How would it fare in a crisis? | Today's holdings replayed through past episodes | Worst replay: the COVID crash |
| What could be done? | Risk-based reweighting of the same holdings, what-ifs | Reweighting barely helps (18.1% to 17.3% volatility): its holdings are one bet |
| Can I just ask? | Tool-calling assistant that may only state computed figures | "How much of my money is really in ICICI Bank?" |

Each model was chosen by out-of-sample evidence and checked against what
followed: none of six alternatives, including gradient boosting and a neural
network, beat the simple HAR volatility model significantly, so the explainable
HAR is used; the 95% VaR was breached in 6.2% of months (Kupiec p = 0.36);
risk-based reweighting lowered realized volatility by 8-12% from 2022 to 2026.

A walkthrough for reviewers is in [docs/demo.md](docs/demo.md).

## Architecture

```mermaid
flowchart LR
    subgraph sources [Official data]
        NSE[NSE bhavcopy, indices,<br/>Nifty 500 list, corporate actions]
        AMFI[AMFI NAVs via mfapi.in]
        AMC[Fund houses' monthly<br/>portfolio disclosures]
    end
    NSE --> DATA[market_data<br/>download, parse, adjust]
    AMFI --> DATA
    AMC --> DATA
    DATA --> ANALYTICS[analytics<br/>valuation, returns, risk,<br/>look-through, benchmarks]
    DATA --> FORECAST[forecasting<br/>HAR volatility]
    FORECAST --> SIM[simulation<br/>VaR, stress tests]
    FORECAST --> OPT[optimization<br/>risk-based reweighting]
    ANALYTICS --> INSIGHTS[insights<br/>health score, insights]
    SIM --> INSIGHTS
    OPT --> INSIGHTS
    INSIGHTS --> CHAT[chat<br/>tool-calling agent]
    LLM[(Groq language model,<br/>optional)] -.-> INSIGHTS
    LLM -.-> CHAT
    INSIGHTS --> API[api<br/>FastAPI]
    CHAT --> API
    API --> DASHBOARD[dashboard<br/>Streamlit]
    API --> APP[Arihant Plus app]
```

Every number shown to a user is computed by Python code from the official
data. The language model only rewords computed facts, and any answer that
states a number not in those facts is rejected.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and
the locked dependencies). Market data is not committed, so build it first;
the first download takes about an hour and can be resumed.

```bash
uv sync
uv run python -m portfolio_intel.market_data download
uv run python -m portfolio_intel.market_data build
uv run python -m portfolio_intel.market_data check
```

Then start the API and the dashboard in two terminals and open
http://localhost:8501:

```bash
uv run python -m portfolio_intel.api
uv run streamlit run src/portfolio_intel/dashboard/app.py
```

Or, with Docker (after building the data as above, since `./data` is mounted):

```bash
docker compose up --build
```

Chat and model-written summaries need a free Groq key in `GROQ_API_KEY`;
everything else works without it.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/portfolio_intel/market_data` | Download and parse NSE and AMFI files; corporate-action adjustment |
| `src/portfolio_intel/analysis` | Return statistics, stationarity tests, correlation clustering |
| `src/portfolio_intel/analytics` | Valuation, performance, benchmarks, risk, concentration, look-through |
| `src/portfolio_intel/forecasting` | Volatility features, baselines, machine learning, HAR in production |
| `src/portfolio_intel/simulation` | Filtered historical simulation, VaR backtest, stress tests |
| `src/portfolio_intel/optimization` | Covariance shrinkage, limits, four allocation methods, walk-forward check |
| `src/portfolio_intel/insights` | Health score, insight rules, grounded summaries, Groq client |
| `src/portfolio_intel/chat` | Tools, agent loop with guard rails, live evaluation |
| `src/portfolio_intel/api` | FastAPI service |
| `src/portfolio_intel/dashboard` | Streamlit dashboard |
| `notebooks/` | One notebook per analysis part, committed with outputs |
| `sample_portfolios/` | Five synthetic portfolios |
| `data/reference/` | Hand-downloaded reference files and how they were obtained |
| `tests/` | Offline tests; `-m integration` runs live checks |

## Status

Work was delivered in parts, one pull request per part.

| Part | Scope | Status |
| ---- | ----- | ------ |
| 0 | Project setup and engineering standards | Done |
| 1 | Data layer from official NSE and AMFI sources | Done |
| 2 | Exploratory data analysis ([notebook](notebooks/01_eda.ipynb)) | Done |
| 3a | Valuation, performance, benchmarks and risk | Done |
| 3b | Concentration, fund look-through and risk contribution ([notebook](notebooks/02_portfolio_analytics.ipynb)) | Done |
| 4a | Volatility forecasting: targets, features, baselines, evaluation | Done |
| 4b | Volatility forecasting: gradient boosting, MLP, significance ([notebook](notebooks/03_volatility_forecasting.ipynb)) | Done |
| 4c | Portfolio-level volatility forecast in the report | Done |
| 5 | Risk simulation, VaR backtest and stress tests ([notebook](notebooks/04_risk_simulation.ipynb)) | Done |
| 6 | Risk-based portfolio optimization ([notebook](notebooks/05_portfolio_optimization.ipynb)) | Done |
| 7 | Health score and insights ([notebook](notebooks/06_health_score.ipynb)) | Done |
| 8 | Chat agent ([notebook](notebooks/07_chat_agent.ipynb)) | In review |
| 9a | Web API | In review |
| 9b | Dashboard | In review |
| 9c | Docker, final documentation and demo | In review |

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
| `concentrated_it` | Mostly IT services stocks (81% of the portfolio) |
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

Results (out of sample, 2022-2026, 53,370 forecasts per model):

| Model | QLIKE | RMSE | MZ slope | vs HAR (Diebold-Mariano p) |
| ----- | ----- | ---- | -------- | -------------------------- |
| HAR + gradient boosting (average) | 0.2017 | 0.088 | 0.84 | 0.058 (not significant at 5%) |
| HAR (5/21/63-day, logs) | 0.2092 | 0.091 | 0.80 | - |
| Gradient boosting | 0.2116 | 0.091 | 0.71 | 0.77 |
| MLP (neural network) | 0.2440 | 0.109 | 0.41 | significantly worse |
| GARCH(1,1) | 0.2474 | 0.109 | 0.62 | significantly worse |
| EWMA (RiskMetrics) | 0.2519 | 0.098 | 0.53 | significantly worse |
| Naive (last 21 days) | 0.3242 | 0.107 | 0.43 | significantly worse |

No model significantly beats HAR, so **HAR is the production model**: as accurate
as anything tested, four explainable coefficients, and usable for mutual funds
(it needs only return history). Machine-learning models are tuned on a
time-based validation year inside each training window, never on a random
hold-out. Details and charts are in
[notebooks/03_volatility_forecasting.ipynb](notebooks/03_volatility_forecasting.ipynb)
(run the command above with `--save-predictions
data/cache/forecast_predictions.parquet` first; the full run takes about six
minutes).

### Portfolio volatility forecast

The portfolio report now includes **next month's forecast volatility** for each
holding and for the whole portfolio. HAR needs only return history, so it also
covers mutual funds (NAVs have no daily high or low). Stocks and funds get
separate HAR fits because HAR reverts towards its training data's long-run
level: a stock-trained HAR forecast funds at 17.6% against 12.7% realized
(QLIKE 0.356), the fund-trained one at 14.3% (QLIKE 0.260). Holding forecasts
are combined with the last year's correlations: sigma_p = sqrt(v' C v).

```bash
uv run python -m portfolio_intel.forecasting --portfolio-backtest
```

Walk-forward check on the five sample portfolios, every 21 trading days from
2022 (290 forecasts):

| Portfolio | QLIKE HAR | QLIKE naive | Mean forecast | Mean realized |
| --------- | --------- | ----------- | ------------- | ------------- |
| balanced | 0.250 | 0.301 | 13.3% | 11.5% |
| concentrated_it | 0.138 | 0.221 | 20.2% | 18.9% |
| high_beta_smallcap | 0.280 | 0.438 | 22.6% | 22.2% |
| over_diversified | 0.236 | 0.262 | 14.9% | 13.2% |
| overlapping_funds | 0.280 | 0.386 | 14.4% | 12.8% |
| All | 0.237 | 0.322 | 17.1% | 15.7% |

HAR beats the naive forecast (last month's volatility) for every portfolio,
with 26% lower loss overall, and errs slightly on the high side.

## Risk simulation and stress tests

The portfolio report includes next month's **value at risk** and **stress
tests**:

- **Filtered historical simulation:** 10,000 simulated months built from real
  past days (keeping correlations), each day's returns divided by the
  volatility at the time and rescaled to today's HAR forecast. Reports VaR and
  CVaR at 95% and 99%, the chance of losing more than 10%, and VaR if
  volatility doubled. Rupee VaR is an estimate, never a ledger amount.
- **VaR backtest** (`uv run python -m portfolio_intel.simulation`): 290
  monthly forecasts on the sample portfolios, 2022-2026. 95% VaR breached in
  6.2% of months (Kupiec p = 0.36), 99% VaR in 0.7% (p = 0.57); both pass.
  The period has no crash as severe as March 2020.
- **Stress tests:** today's holdings replayed through the COVID crash, the
  worst day, the 2022 sell-off, election-results day 2024 and the 2024-25
  correction (unlisted holdings use beta times the Nifty move), plus a 10%
  market fall and a 20% fall in the portfolio's largest sector.

Market-regime models (for example hidden Markov models) were left out: the
independent-bets analysis and volatility forecasts already cover what they
would add.

## Risk-based optimization

The portfolio report suggests how the **same holdings** could be weighted to
spread risk better. No new securities are suggested and no return forecast is
used (Part 2 found returns unpredictable), so every method works from the
covariance forecast alone: HAR volatilities and last year's correlations with
Ledoit-Wolf shrinkage.

- **Methods:** inverse volatility, minimum variance, equal risk contribution
  (risk parity) and hierarchical risk parity.
- **Limits:** long-only, at most 20% per holding and 30% per sector after
  looking through funds. When the holdings cannot meet 30% (concentrated_it
  needs 40%), the lowest feasible cap is used and reported. Minimum variance
  and equal risk contribution are optimized within the limits; the two simple
  rules report any limit they break.
- **Each suggestion shows** forecast volatility, simulated VaR, the largest
  sector, effective holdings, the largest group of holdings that move
  together, turnover and approximate rupee changes (estimates, not orders).
- **Walk-forward check** (`uv run python -m portfolio_intel.optimization`):
  290 monthly reallocations on the sample portfolios, 2022-2026. Every method
  lowered realized volatility (by 8-12% on average, in about 4 of 5 months)
  with almost the same return; equal risk contribution cut it by 9% overall
  and 20% for concentrated_it, with 31% average turnover. Reweighting did not
  help overlapping_funds, whose funds are one bet. Taxes and trading costs are
  not modelled, and the check uses today's fund holdings for every date.

## Health score and insights

`uv run python -m portfolio_intel.insights sample_portfolios/balanced.csv`
prints a portfolio's health score, its insights and a plain-English summary.

- **Health score (0-100):** 14 criteria in five components (diversification
  30%, risk concentration 20%, market risk 25%, efficiency 15%, structure 10%).
  Each criterion scores 100 at a stated "good" threshold and 0 at a "poor" one,
  linearly in between, so every point can be explained. Rules rather than a
  trained model, because there is no labelled data on portfolio health. The
  sample portfolios score from 85 (balanced) to 37 (concentrated_it and
  overlapping_funds), and the ranking holds under 2,000 random weightings.
- **Insights:** specific findings with their numbers and a possible direction,
  most serious first (for example "ICICIBANK is 27.2% of the portfolio after
  looking through funds").
- **Summary:** written by a language model on Groq's free tier
  (`openai/gpt-oss-120b`) from the score and insights only. Every number in the
  answer must appear in those facts, otherwise a fixed template is used. The
  template is also used when no key is set or Groq is unavailable.

To use the model, create a free key at console.groq.com and set it for your
user (then open a new terminal):

```powershell
setx GROQ_API_KEY "your-key-here"
```

`GROQ_MODEL` optionally selects another Groq model. `uv run pytest -m integration`
includes a live Groq check, skipped when no key is set.

## Chat agent

`uv run python -m portfolio_intel.chat sample_portfolios/overlapping_funds.csv`
opens a chat about one portfolio (needs `GROQ_API_KEY`).

- **A plain tool-calling loop** on the Groq client, with no agent framework:
  the model chooses among nine tools that read the analytics (overview,
  insights, holdings, performance, exposure to a stock or sector, risk,
  reallocation, metric definitions) and a what-if that re-scores moved weights
  with the Part 6 code. Tools return numbers already formatted, so the model
  copies rather than computes.
- **Guard rails:** every number in an answer must appear in a tool result or
  the question (one correction round, then the answer is withheld); price
  predictions, new securities, share quantities, tax and unrelated questions
  get a fixed refusal; at most six tool rounds per question; the last four
  questions and answers are kept as context.
- **Live evaluation** (`uv run python -m portfolio_intel.chat.evaluation`):
  25 cases with expected figures written out by hand. First run 21 of 25,
  second run 19 of 25; all out-of-scope questions were declined and no
  invented number reached the user. The main remaining risk is a correct
  number given the wrong meaning (for example a share of money described as a
  share of risk), which led to clearer tool labels and prompt rules; those
  last fixes are tested offline but not yet re-evaluated live.
  [notebooks/07_chat_agent.ipynb](notebooks/07_chat_agent.ipynb) shows every
  answer and failure.

## Web API

`uv run python -m portfolio_intel.api` loads the market data, fits the
volatility models (about half a minute) and serves the API at
http://127.0.0.1:8000, with interactive documentation at `/docs`.

| Endpoint | What it does |
| --- | --- |
| `POST /portfolios` | Upload a portfolio CSV; returns an id |
| `POST /portfolios/samples/{name}` | Analyse a sample portfolio (`GET /samples` lists them) |
| `GET /portfolios/{id}` | Valuation, returns, benchmarks, holdings, look-through, sectors |
| `GET /portfolios/{id}/performance` | Daily growth beside Nifty 50 and Nifty 500; recent-period returns of the portfolio, benchmarks and each holding |
| `GET /portfolios/{id}/health` | Health score, components, insights, summary |
| `GET /portfolios/{id}/risk` | Forecast volatility, simulated loss, stress tests |
| `GET /portfolios/{id}/reallocation` | Current weights and four risk-based reweightings |
| `POST /portfolios/{id}/what-if` | Move weight between holdings and compare |
| `POST /portfolios/{id}/chat` | Ask the assistant (503 without `GROQ_API_KEY`) |
| `GET /health` | Service status and data date |

- **Any NSE stock or AMFI fund** can be uploaded. Fund NAVs not yet
  downloaded are fetched from mfapi.in on demand. A fund without a holdings
  disclosure on file is analysed as one block, and the response and insights
  say look-through was not possible for it.
- **Uploads are validated**: at most 100 KB of UTF-8 CSV, every row checked,
  and every problem that prevents analysis returned as a list (for example a
  stock with a price jump that no split or bonus explains, such as a demerger).
- **Money is sent as decimal strings**; weights and returns are fractions
  (0.272 means 27.2%).
- Each portfolio is analysed once (a few seconds) and kept in memory (at most
  50); later requests take milliseconds.
- **Local use only.** There is no authentication. Before serving beyond one
  machine it needs authentication, per-user access control and rate limits.

## Dashboard

With the API running, start the dashboard in a second terminal:

```
uv run streamlit run src/portfolio_intel/dashboard/app.py
```

It opens at http://localhost:8501. Choose a sample portfolio or upload a CSV
in the sidebar; tabs show the overview (value, returns, holdings with their
share of money and of risk, true exposure and sectors after looking through
funds), performance (growth beside Nifty 50 and Nifty 500 over a chosen
period, every line restarting at 0% so they compare fairly, and returns over
recent periods for the portfolio and each holding), health score and
insights, risk and stress tests, the reallocation comparison, a what-if and
chat.

The dashboard talks only to the API (`PORTFOLIO_API_URL`, default
http://127.0.0.1:8000), exactly as an app such as Arihant Plus would, and
parses every response into the API's own schemas, so a mismatch fails loudly
instead of showing wrong numbers.

## Known limitations

Data:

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

- **Fund holdings are October 2026 disclosures** for every date, including
  historical backtests; funds without a disclosure on file are not looked
  through (and are flagged).

Models and delivery:

- **Sample portfolios carry hindsight.** They were built in 2026 from stocks
  that exist today; comparisons between methods are fair, absolute returns are
  not.
- **No taxes or trading costs** in reallocation suggestions.
- **The language model only rewords.** Its numbers are checked, but a wrong
  word with a right number cannot be caught automatically (see the Part 8
  evaluation).
- **No authentication** in the API or dashboard: local use only.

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

CI runs the same checks and also builds the Docker image and smoke-tests it.

Engineering standards, including the project-specific exceptions, are in
[AGENTS.md](AGENTS.md).
