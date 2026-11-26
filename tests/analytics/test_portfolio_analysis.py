from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from portfolio_intel.analytics.portfolio_analysis import (
    analyze_performance,
    build_market_data,
    latest_equity_prices,
    latest_nav,
)
from portfolio_intel.analytics.valuation import PricePoint
from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from portfolio_intel.market_data.nav import NavHistory
from portfolio_intel.portfolio import AssetType, Lot

START = date(2024, 1, 1)
TRADING_DAYS = [START + timedelta(days=offset) for offset in range(120)]
AS_OF = TRADING_DAYS[-1]
BONUS_DAY = TRADING_DAYS[60]


def make_tables() -> tuple[pd.DataFrame, pd.DataFrame, NavHistory]:
    """A stock with a 1:1 bonus halfway, two indices and one fund."""
    rng = np.random.default_rng(3)
    index_level = 20000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(TRADING_DAYS))))
    stock_level = 100 * index_level / index_level[0]

    # Raw stock prices halve from the bonus day, as NSE bhavcopies show them.
    raw_paise = [
        round(level * 100 / (2 if day >= BONUS_DAY else 1))
        for day, level in zip(TRADING_DAYS, stock_level, strict=True)
    ]
    price_table = pd.DataFrame(
        {"trade_date": TRADING_DAYS, "symbol": "ABC", "close_paise": raw_paise}
    )
    index_table = pd.concat(
        [
            pd.DataFrame(
                {"index_name": name, "trade_date": TRADING_DAYS, "close": index_level}
            )
            for name in ("Nifty 50", "Nifty 500")
        ],
        ignore_index=True,
    )
    # The fund skips two publishing days; those gaps are carried forward.
    skipped_days = {TRADING_DAYS[10], TRADING_DAYS[11]}
    fund = NavHistory(
        "120716",
        "Test Index Fund",
        {
            day: Decimal(str(round(level / 200, 4)))
            for day, level in zip(TRADING_DAYS, index_level, strict=True)
            if day not in skipped_days
        },
    )
    return price_table, index_table, fund


def make_lots() -> list[Lot]:
    # Quantities are as held today, after the bonus doubled the share count.
    return [
        Lot(AssetType.EQUITY, "ABC", Decimal("20"), Decimal("50"), START),
        Lot(AssetType.MUTUAL_FUND, "120716", Decimal("10.5"), Decimal("100"), START),
    ]


def test_latest_equity_price_is_the_exact_raw_close() -> None:
    price_table, _, _ = make_tables()

    prices = latest_equity_prices(price_table, ["ABC"], as_of=AS_OF)

    last_paise = int(price_table["close_paise"].iloc[-1])
    assert prices == {"ABC": PricePoint(AS_OF, Decimal(last_paise) / 100)}


def test_latest_nav_is_none_before_the_first_nav() -> None:
    _, _, fund = make_tables()

    nav_point = latest_nav(fund, as_of=START - timedelta(days=1))

    assert nav_point is None


def test_full_analysis_runs_on_adjusted_prices_and_navs() -> None:
    price_table, index_table, fund = make_tables()
    bonus = CorporateAction("ABC", BONUS_DAY, ActionKind.BONUS, Fraction(1, 2))
    market_data = build_market_data(
        make_lots(),
        price_table=price_table,
        index_table=index_table,
        corporate_actions=[bonus],
        nav_histories={"120716": fund},
        as_of=AS_OF,
    )

    performance = analyze_performance(make_lots(), market_data, as_of=AS_OF)

    # Without the bonus adjustment the history would show a 50% one-day loss.
    assert performance.risk.max_drawdown > -0.20
    assert {holding.identifier for holding in performance.holdings} == {"ABC", "120716"}
    assert sum(performance.weights.values()) == pytest.approx(1.0)
    # Both holdings track the same index, so beta is close to one.
    assert performance.benchmarks[0].beta == pytest.approx(1.0, abs=0.05)
    assert performance.primary_benchmark in {"Nifty 50", "Nifty 500"}
