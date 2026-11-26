"""Exact representations of rupee amounts.

Exchange prices are quoted with at most two decimals, so they are stored as
whole paise (int). That keeps money arithmetic exact and makes conversion to
float64 for statistics a single, explicit step.
"""

from decimal import Decimal, InvalidOperation

PAISE_PER_RUPEE = 100


class InvalidAmountError(ValueError):
    """Text could not be read as an exact decimal amount."""


def parse_decimal(text: str) -> Decimal:
    """Parse a finite decimal number, such as a price or quantity, exactly."""
    try:
        amount = Decimal(text.strip())
    except InvalidOperation as exc:
        raise InvalidAmountError(f"Not a decimal amount: {text!r}") from exc

    if not amount.is_finite():
        raise InvalidAmountError(f"Amount must be finite: {text!r}")
    return amount


def parse_paise(text: str) -> int:
    """Convert a rupee price such as ``"1334.35"`` into whole paise (133435).

    Raises:
        InvalidAmountError: The text is not a number or has fractional paise.
    """
    paise = parse_decimal(text) * PAISE_PER_RUPEE

    # A fractional paise means the source is not an exchange price.
    if paise != paise.to_integral_value():
        raise InvalidAmountError(f"Price has fractional paise: {text!r}")
    return int(paise)


def paise_to_rupees(paise: int) -> Decimal:
    """Exact rupee value of a whole-paise amount."""
    return Decimal(paise) / PAISE_PER_RUPEE
