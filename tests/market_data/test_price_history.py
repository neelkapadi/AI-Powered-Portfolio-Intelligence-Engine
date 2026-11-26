from datetime import date
from fractions import Fraction

import pandas as pd
import pytest

from portfolio_intel.market_data.corporate_actions import ActionKind, CorporateAction
from portfolio_intel.market_data.price_history import (
    MissingPriceDataError,
    PriceJump,
    adjust_for_corporate_actions,
    find_unexplained_jumps,
    to_close_rupees,
)

BEFORE_BONUS, EX_DATE = date(2024, 10, 25), date(2024, 10, 28)
RELIANCE_BONUS = CorporateAction("RELIANCE", EX_DATE, ActionKind.BONUS, Fraction(1, 2))


def make_price_table() -> pd.DataFrame:
    """Reliance before and on its 1:1 bonus ex-date, plus one TCS close."""
    return pd.DataFrame(
        {
            "trade_date": [BEFORE_BONUS, EX_DATE, EX_DATE],
            "symbol": ["RELIANCE", "RELIANCE", "TCS"],
            "close_paise": [265570, 133435, 400000],
        }
    )


def test_close_rupees_has_one_column_per_symbol_in_requested_order() -> None:
    closes = to_close_rupees(make_price_table(), ["TCS", "RELIANCE"])

    assert list(closes.columns) == ["TCS", "RELIANCE"]
    assert closes.at[EX_DATE, "RELIANCE"] == 1334.35
    assert closes.at[EX_DATE, "TCS"] == 4000.0


def test_symbol_without_prices_raises() -> None:
    with pytest.raises(MissingPriceDataError, match="UNKNOWN"):
        to_close_rupees(make_price_table(), ["RELIANCE", "UNKNOWN"])


def test_bonus_halves_prices_before_the_ex_date_only() -> None:
    closes = to_close_rupees(make_price_table(), ["RELIANCE"])

    adjusted = adjust_for_corporate_actions(closes, [RELIANCE_BONUS])

    assert adjusted.at[BEFORE_BONUS, "RELIANCE"] == pytest.approx(1327.85)
    assert adjusted.at[EX_DATE, "RELIANCE"] == pytest.approx(1334.35)
    assert closes.at[BEFORE_BONUS, "RELIANCE"] == pytest.approx(2655.70)


def test_unadjusted_bonus_is_reported_as_a_jump() -> None:
    closes = to_close_rupees(make_price_table(), ["RELIANCE"])

    jumps = find_unexplained_jumps(closes)

    assert len(jumps) == 1
    assert jumps[0].symbol == "RELIANCE"
    assert jumps[0].trade_date == EX_DATE
    assert jumps[0].change == pytest.approx(1334.35 / 2655.70 - 1)


def test_adjusted_bonus_leaves_no_jump() -> None:
    closes = to_close_rupees(make_price_table(), ["RELIANCE"])
    adjusted = adjust_for_corporate_actions(closes, [RELIANCE_BONUS])

    jumps = find_unexplained_jumps(adjusted)

    assert jumps == []


def test_move_exactly_at_threshold_is_not_a_jump() -> None:
    closes = pd.DataFrame(
        {"ABC": [100.0, 125.0]}, index=[date(2024, 1, 1), date(2024, 1, 2)]
    )

    at_threshold = find_unexplained_jumps(closes, threshold=0.25)
    below_threshold = find_unexplained_jumps(closes, threshold=0.24)

    assert at_threshold == []
    assert below_threshold == [PriceJump("ABC", date(2024, 1, 2), 0.25)]
