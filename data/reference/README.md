# Reference files

Files here cannot be fetched by code, so they are downloaded by hand and
committed. Everything else under `data/` is reproducible and gitignored.

## NSE corporate actions (`nse_corporate_actions*.csv`)

Used to adjust prices for bonus issues and face-value splits. NSE's corporate
actions API rejects automated clients, so the export is downloaded from the
website:

1. Open <https://www.nseindia.com/companies-listing/corporate-filings-actions>.
2. Choose the **Equity** tab and the **Custom** date filter.
3. Set the range from 01-01-2019 to today. If NSE limits the range, download
   one year at a time.
4. Click **Download (.csv)**.
5. Save each file here as `nse_corporate_actions_<from>_<to>.csv`, for example
   `nse_corporate_actions_2019-01-01_2019-12-31.csv`.

Overlapping files are fine: repeated rows are merged, and conflicting rows
raise an error.

## Mutual fund holdings (`fund_holdings_<YYYY-MM>.csv`)

Used to look through funds to the stocks they hold. Every fund house publishes
its full portfolio each month (SEBI requirement); there is no bulk download, so
the files were downloaded from each fund house's official website. The raw
files (33 MB for October 2026) are kept locally in `fund_holdings_2026-10/` and
not committed; the CSV extracted from them is.

| Fund (AMFI code) | Source page | File |
| --- | --- | --- |
| HDFC Flexi Cap (118955), HDFC Mid Cap (118989) | <https://www.hdfcfund.com/statutory-disclosure/portfolio/monthly-portfolio> | `Monthly HDFC Flexi Cap Fund - 31 October 2026.xlsx`, `Monthly HDFC Mid Cap Fund - 31 October 2026.xlsx` |
| Axis Small Cap (125354) | <https://www.axismf.com/statutory-disclosures> → Portfolios → Monthly | `Final_Monthly_Portfolio_31_10_2026_53a599066b.xlsx` (sheet `AXISSCF`) |
| Parag Parikh Flexi Cap (122639) | <https://amc.ppfas.com/downloads/portfolio-disclosure/> | `PPFCF_PPFAS_Monthly_Portfolio_Report_October_31_2026.xlsx` |
| Nippon India Small Cap (118778) | <https://mf.nipponindiaim.com/investor-service/downloads/factsheet-portfolio-and-other-disclosures> | `NIMF-MONTHLY-PORTFOLIO-31-Oct-26.xls` (sheet `SC`) |
| ICICI Prudential Large Cap (120586) | <https://www.icicipruamc.com/media-center/downloads> (search "monthly portfolio") | `Monthly-Portfolio-Disclosure-October-2026.zip` (member `ICICI Prudential Large Cap Fund.xlsx`) |
| SBI Large Cap (119598) | <https://www.sbimf.com/portfolios> | `All-Schemes-Monthly-Portfolio---as-on-31st-October-2026.xlsx` (sheet `SBLUECHIP`) |
| Mirae Asset Large Cap (118825) | <https://www.miraeassetmf.co.in/downloads/portfolio> | `miiof_oct2026.xlsx` |
| UTI Nifty 50 Index (120716) | <https://www.utimf.com/downloads/consolidate-all-portfolio-disclosure> | `uti_mf_scheme_portfolios_31.10.2026_1.zip` (member `Sebi Exposure as on 31 Oct 2026_FINAL.xlsx`) |

Rebuild the CSV with:

```bash
uv sync --group reference-data
uv run python scripts/build_fund_holdings.py
```

The script finds each fund's ISIN rows, converts weights to percent of net
assets (some houses publish 9.28, others 0.0928), rebuilds weights marked as
"below 0.01%" from market value, and checks that each fund's securities cover
80-101% of its assets. Holdings are a 31 October 2026 snapshot.
