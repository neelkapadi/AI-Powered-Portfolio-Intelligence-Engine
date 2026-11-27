from pathlib import Path

from portfolio_intel.forecasting.training_data import load_training_prices
from portfolio_intel.market_data.pipeline import DataPaths
from tests.analytics.test_portfolio_analysis import make_tables
from tests.market_data.test_nav import make_response

NAV_ROWS = [
    {"date": "22-11-2026", "nav": "100.0"},
    {"date": "23-11-2026", "nav": "101.0"},
]


def test_only_funds_in_the_training_portfolios_are_used(tmp_path: Path) -> None:
    portfolios = tmp_path / "portfolios"
    portfolios.mkdir()
    (portfolios / "one.csv").write_text(
        "asset_type,identifier,quantity,purchase_price_inr,purchase_date\n"
        "EQUITY,ABC,10,50,2024-01-01\n"
        "MUTUAL_FUND,120716,5,100,2024-01-01\n",
        encoding="utf-8",
    )
    paths = DataPaths(tmp_path / "data")
    # A second NAV on disk, as an uploaded portfolio would leave behind.
    for code in ("120716", "122640"):
        paths.nav_path(code).parent.mkdir(parents=True, exist_ok=True)
        paths.nav_path(code).write_bytes(make_response(NAV_ROWS, scheme_code=code))
    price_table, _, _ = make_tables()

    stocks, funds = load_training_prices(
        paths, price_table=price_table, corporate_actions=[], portfolio_dir=portfolios
    )

    assert list(stocks.columns) == ["ABC"]
    assert list(funds.columns) == ["120716"]
