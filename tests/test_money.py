from decimal import Decimal

import pytest

from portfolio_intel.money import InvalidAmountError, paise_to_rupees, parse_paise


@pytest.mark.parametrize(
    ("text", "expected_paise"),
    [("1334.35", 133435), ("100", 10000), ("0.05", 5), (" 42.10 ", 4210)],
)
def test_parse_paise_converts_rupee_text_exactly(
    text: str, expected_paise: int
) -> None:
    paise = parse_paise(text)

    assert paise == expected_paise


@pytest.mark.parametrize("text", ["1.005", "abc", "", "NaN", "Infinity"])
def test_parse_paise_rejects_non_prices(text: str) -> None:
    with pytest.raises(InvalidAmountError):
        parse_paise(text)


def test_paise_to_rupees_is_exact() -> None:
    rupees = paise_to_rupees(133435)

    assert rupees == Decimal("1334.35")
