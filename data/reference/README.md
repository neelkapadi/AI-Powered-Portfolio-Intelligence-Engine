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
