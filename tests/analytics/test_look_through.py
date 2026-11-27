import pandas as pd
import pytest

from portfolio_intel.analytics.look_through import (
    OTHER_ASSETS,
    UNDISCLOSED_FUNDS,
    fund_overlap,
    fund_overlap_matrix,
    look_through_exposures,
    undisclosed_funds,
)

ISIN_A, ISIN_B, FOREIGN_ISIN = "INE000A01011", "INE000B01011", "US0000000001"
SYMBOLS = {ISIN_A: "AAA", ISIN_B: "BBB"}


def make_fund_holdings() -> pd.DataFrame:
    """Fund F1: 40% AAA, 50% BBB, 5% a foreign share, 5% cash (not listed)."""
    return pd.DataFrame(
        {
            "scheme_code": ["F1", "F1", "F1", "F2", "F2"],
            "isin": [ISIN_A, ISIN_B, FOREIGN_ISIN, ISIN_A, ISIN_B],
            "weight": [0.40, 0.50, 0.05, 0.10, 0.90],
        }
    )


def test_direct_and_fund_holdings_of_one_stock_are_added() -> None:
    weights = {"AAA": 0.5, "F1": 0.5}

    exposures = look_through_exposures(
        weights,
        fund_codes={"F1"},
        fund_holdings=make_fund_holdings(),
        isin_symbols=SYMBOLS,
    )

    by_symbol = {exposure.symbol: exposure for exposure in exposures}
    # AAA: 0.5 direct + 0.5 x 40% via the fund.
    assert by_symbol["AAA"].direct_weight == pytest.approx(0.5)
    assert by_symbol["AAA"].via_funds_weight == pytest.approx(0.2)
    assert by_symbol["BBB"].total_weight == pytest.approx(0.25)
    # Foreign share (2.5%) and cash (2.5%) are grouped together.
    assert by_symbol[OTHER_ASSETS].total_weight == pytest.approx(0.05)
    assert sum(exposure.total_weight for exposure in exposures) == pytest.approx(1.0)
    assert exposures[0].symbol == "AAA"


def test_fund_without_disclosed_holdings_is_kept_as_one_line() -> None:
    exposures = look_through_exposures(
        {"AAA": 0.6, "F9": 0.4},
        fund_codes={"F9"},
        fund_holdings=make_fund_holdings(),
        isin_symbols=SYMBOLS,
    )

    by_symbol = {exposure.symbol: exposure for exposure in exposures}
    assert by_symbol[UNDISCLOSED_FUNDS].via_funds_weight == pytest.approx(0.4)
    assert by_symbol["AAA"].total_weight == pytest.approx(0.6)
    assert sum(exposure.total_weight for exposure in exposures) == pytest.approx(1.0)


def test_undisclosed_funds_are_listed() -> None:
    assert undisclosed_funds({"F9", "F1"}, make_fund_holdings()) == ["F9"]


def test_overlap_is_the_sum_of_smaller_weights() -> None:
    # Common stocks: AAA min(40%, 10%) + BBB min(50%, 90%) = 60%.
    overlap = fund_overlap(make_fund_holdings(), "F1", "F2")

    assert overlap == pytest.approx(0.60)


def test_overlap_matrix_is_symmetric_with_ones_on_the_diagonal() -> None:
    matrix = fund_overlap_matrix(make_fund_holdings(), ["F1", "F2"])

    assert matrix.at["F1", "F1"] == 1.0
    assert matrix.at["F1", "F2"] == pytest.approx(0.60)
    assert matrix.at["F2", "F1"] == pytest.approx(0.60)
