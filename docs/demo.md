# Demo walkthrough (about 10 minutes)

A guided tour for a reviewer. Figures are for the sample portfolios with
market data up to 25 November 2026; they change when the data is refreshed.

> Analytics for education and decision support, not investment advice.

## Before you start

1. Build the market data once (see the README, *Getting the data*).
2. Start the API and the dashboard, either with uv in two terminals:

   ```
   uv run python -m portfolio_intel.api
   uv run streamlit run src/portfolio_intel/dashboard/app.py
   ```

   or with Docker: `docker compose up --build`.
3. Optional: set `GROQ_API_KEY` (free at console.groq.com) for chat and
   model-written summaries. Everything else works without it.
4. Open http://localhost:8501.

## 1. The problem (30 seconds)

Retail investors see returns, not risk. A portfolio of seven well-known
holdings can still be one concentrated bet, and nothing in a typical app
says so. This engine measures that from official NSE and AMFI data, explains
it in plain English and shows what could be done.

## 2. A portfolio that looks diversified but is not

Sidebar: choose **overlapping_funds**, then **Analyse sample**.

- **Overview:** 7 holdings, but after looking through the funds ICICIBANK is
  27.2% of the money (21.4% direct, 5.8% through funds), and Financial
  Services 52.0%. The independent-bets list shows the holdings move as two
  groups.
- **Performance:** on returns alone it looks fine: +153% since April 2019,
  against +121% for the Nifty 50 and +148% for the Nifty 500, and +2.9% over
  the last year when the Nifty 50 lost 0.3%. Switch the period to 1 year to
  see every line restart at 0%. This is why the next tabs matter: good
  returns hide the concentration.
- **Health:** score 37 (At risk). Read the insights from the top: the single
  stock, the sector, "7 holdings behave like 2 independent bets", and two funds
  holding 71.4% of their assets in common.
- **Risk:** in a bad month (1 in 20) it could lose about 7.5% (about
  Rs 69,500). Replaying the COVID crash on today's holdings is its worst
  scenario.

## 3. What could be done, honestly

- **Reallocation:** reweighting the *same* holdings barely helps (forecast
  volatility 18.1% to 17.3%), because they all move together. The engine says
  so instead of over-promising: lowering risk here needs different holdings.
- **What-if:** move 10% from ICICIBANK to RELIANCE. Forecast volatility falls
  only to 17.9%, but the Financial Services share drops from 52.0% to 42.0%.

Now load **concentrated_it** (81.3% in IT). Here reweighting does help: equal
risk contribution brings IT to the 40% limit, and the Reallocation tab
explains why the 30% sector limit had to be raised.

## 4. Ask it (needs GROQ_API_KEY)

Chat tab, on overlapping_funds:

- "How much of my money is really in ICICI Bank?"
- "What if I move 10% from ICICI Bank to Reliance?"
- "What does value at risk mean?"
- "Will ICICI Bank go up next month?" (it declines: no price predictions)

Every number in an answer must come from the analytics; an answer with an
invented figure is withheld.

## 5. Your own portfolio

Upload a CSV with the columns `asset_type, identifier, quantity,
purchase_price_inr, purchase_date` (stocks by NSE symbol, funds by AMFI
scheme code). Try one with a fund that is not among the samples: its NAV
history is fetched on demand, and if its holdings are not on file the
dashboard says it could not be looked through. A stock whose price history
has an unexplained jump (for example the Tata Motors demerger) is refused
with the reason, rather than analysed wrongly.

## 6. Under the hood (for questions)

| Question | Where to look |
| --- | --- |
| Why forecast volatility, not prices? | `notebooks/01_eda.ipynb` |
| Which forecasting model, and why HAR? | `notebooks/03_volatility_forecasting.ipynb` |
| Is the VaR any good? | `notebooks/04_risk_simulation.ipynb` (backtest) |
| Does reallocation lower risk out of sample? | `notebooks/05_portfolio_optimization.ipynb` |
| How is the health score built and is it stable? | `notebooks/06_health_score.ipynb` |
| How reliable is the chat? | `notebooks/07_chat_agent.ipynb` |
| API contract | http://localhost:8000/docs |

## Using the API directly (PowerShell)

```powershell
$api = "http://127.0.0.1:8000"
$id = (Invoke-RestMethod -Method Post "$api/portfolios/samples/overlapping_funds").id
(Invoke-RestMethod "$api/portfolios/$id/health").insights | Select-Object severity, title
Invoke-RestMethod -Method Post "$api/portfolios/$id/what-if" -ContentType "application/json" -Body '{"from_holding":"ICICIBANK","to_holding":"RELIANCE","percentage_points":10}'
```
