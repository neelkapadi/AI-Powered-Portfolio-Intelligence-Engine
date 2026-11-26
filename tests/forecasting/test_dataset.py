from datetime import date, timedelta

import numpy as np
import pandas as pd

from portfolio_intel.forecasting.dataset import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    TARGET_COLUMN,
    build_panel,
)

DAYS = [date(2024, 1, 1) + timedelta(days=offset) for offset in range(150)]


def make_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(12)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(DAYS))))
    price_table = pd.DataFrame(
        {
            "trade_date": DAYS,
            "symbol": "ABC",
            "open_paise": np.round(closes * 100).astype("int64"),
            "high_paise": np.round(closes * 101).astype("int64"),
            "low_paise": np.round(closes * 99).astype("int64"),
            "close_paise": np.round(closes * 100).astype("int64"),
        }
    )
    index_table = pd.concat(
        [
            pd.DataFrame(
                {"index_name": "India VIX", "trade_date": DAYS, "close": 15.0}
            ),
            pd.DataFrame(
                {"index_name": "Nifty 50", "trade_date": DAYS, "close": closes * 200}
            ),
        ],
        ignore_index=True,
    )
    return price_table, index_table


def test_panel_has_complete_features_and_a_future_target() -> None:
    price_table, index_table = make_tables()

    panel = build_panel(price_table, index_table, symbols=["ABC"], corporate_actions=[])

    assert not panel[list(FEATURE_COLUMNS)].isna().any().any()
    # 63 days are needed for the longest feature, after the first day's return.
    assert panel["trade_date"].iloc[0] == DAYS[63]
    assert panel["india_vix"].eq(0.15).all()
    assert panel[TARGET_COLUMN].iloc[-HORIZON_DAYS:].isna().all()
    assert panel[TARGET_COLUMN].iloc[:-HORIZON_DAYS].notna().all()
