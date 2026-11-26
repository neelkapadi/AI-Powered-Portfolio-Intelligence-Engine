import pytest

from portfolio_intel.analytics.concentration import (
    UNCLASSIFIED_SECTOR,
    effective_number_of_holdings,
    herfindahl_index,
    sector_weights,
    top_weight,
)


@pytest.mark.parametrize("count", [1, 4, 10])
def test_equal_weights_give_hhi_of_one_over_n(count: int) -> None:
    weights = {f"S{position}": 1 / count for position in range(count)}

    index = herfindahl_index(weights)

    assert index == pytest.approx(1 / count)
    assert effective_number_of_holdings(weights) == pytest.approx(count)


def test_unequal_weights_count_as_fewer_holdings() -> None:
    # 0.5² + 0.25² + 0.25² = 0.375, which behaves like 2.67 equal holdings.
    weights = {"A": 0.5, "B": 0.25, "C": 0.25}

    effective = effective_number_of_holdings(weights)

    assert effective == pytest.approx(1 / 0.375)


def test_weights_that_do_not_add_up_raise() -> None:
    with pytest.raises(ValueError, match="add up to 1"):
        herfindahl_index({"A": 0.5, "B": 0.4})


def test_top_weight_adds_the_largest_holdings() -> None:
    weights = {"A": 0.1, "B": 0.4, "C": 0.3, "D": 0.2}

    largest_two = top_weight(weights, count=2)

    assert largest_two == pytest.approx(0.7)


def test_sector_weights_group_unknown_symbols_as_unclassified() -> None:
    weights = {"TCS": 0.5, "INFY": 0.3, "XYZ": 0.2}
    sectors = {"TCS": "Information Technology", "INFY": "Information Technology"}

    totals = sector_weights(weights, sectors)

    assert totals == pytest.approx(
        {"Information Technology": 0.8, UNCLASSIFIED_SECTOR: 0.2}
    )
    assert list(totals) == ["Information Technology", UNCLASSIFIED_SECTOR]
