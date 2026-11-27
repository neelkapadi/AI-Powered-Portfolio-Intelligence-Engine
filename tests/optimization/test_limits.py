import pandas as pd
import pytest

from portfolio_intel.analytics.look_through import OTHER_ASSETS_NAME
from portfolio_intel.optimization.limits import (
    WeightLimits,
    build_weight_limits,
    holding_cap_for,
    is_feasible,
    limit_breaches,
    lowest_feasible_sector_cap,
    sector_exposure_matrix,
)

FUND_HOLDINGS = pd.DataFrame(
    {
        "scheme_code": ["100", "100", "100"],
        "isin": ["INE001", "INE002", "INE003"],
        "weight": [0.5, 0.3, 0.1],
    }
)
ISIN_SYMBOLS = {"INE001": "BANKA", "INE002": "SOFTA", "INE003": "FOREIGN"}
INDUSTRIES = {"BANKA": "Banks", "BANKB": "Banks", "SOFTA": "IT"}


def test_fund_exposure_is_spread_over_its_stocks_sectors() -> None:
    matrix = sector_exposure_matrix(
        ["BANKB", "100", "NOTLISTED"],
        fund_codes={"100"},
        fund_holdings=FUND_HOLDINGS,
        isin_symbols=ISIN_SYMBOLS,
        industries=INDUSTRIES,
    )

    assert matrix.index.tolist() == ["Banks", "IT"]
    assert matrix["BANKB"].tolist() == [1.0, 0.0]
    assert matrix["100"].tolist() == pytest.approx([0.5, 0.3])
    # Stocks outside the Nifty 500 and the fund's other assets are not capped.
    assert matrix["NOTLISTED"].tolist() == [0.0, 0.0]
    assert OTHER_ASSETS_NAME not in matrix.index


@pytest.mark.parametrize(("count", "expected"), [(10, 0.20), (5, 0.20), (3, 1 / 3)])
def test_holding_cap_is_twenty_percent_or_an_equal_share(
    count: int, expected: float
) -> None:
    assert holding_cap_for(count) == pytest.approx(expected)


def test_three_it_stocks_of_five_cannot_stay_under_thirty_percent() -> None:
    # Two non-IT holdings capped at 20% each leave at least 60% in IT.
    sectors = pd.DataFrame(
        [[1.0, 1.0, 1.0, 0.0, 0.0]], index=["IT"], columns=list("ABCDE")
    )

    cap = lowest_feasible_sector_cap(sectors, holding_cap=0.2)

    assert cap == pytest.approx(0.60)
    assert not is_feasible(sectors, holding_cap=0.2, sector_cap=0.55)


def test_a_feasible_preferred_cap_is_kept() -> None:
    sectors = pd.DataFrame(
        [[1.0, 0.0, 0.0, 0.0, 0.0]], index=["IT"], columns=list("ABCDE")
    )

    limits = build_weight_limits(sectors)

    assert limits.holding_cap == pytest.approx(0.2)
    assert limits.sector_cap == pytest.approx(0.30)


def test_breaches_name_the_holding_and_the_sector() -> None:
    sectors = pd.DataFrame([[1.0, 1.0, 0.0]], index=["Banks"], columns=list("ABC"))
    limits = WeightLimits(holding_cap=0.4, sector_exposures=sectors, sector_cap=0.5)

    breaches = limit_breaches({"A": 0.45, "B": 0.25, "C": 0.30}, limits)

    assert breaches == ["A 45.0% > 40%", "Banks 70.0% > 50%"]


def test_excess_from_rounding_is_not_reported_as_a_breach() -> None:
    sectors = pd.DataFrame([[1.0, 0.0]], index=["Banks"], columns=list("AB"))
    limits = WeightLimits(holding_cap=0.5, sector_exposures=sectors, sector_cap=0.6)

    breaches = limit_breaches({"A": 0.5004, "B": 0.4996}, limits)

    assert breaches == []
