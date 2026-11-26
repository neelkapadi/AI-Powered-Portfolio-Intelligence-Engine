"""Read splits and bonus issues from NSE's corporate actions file.

The file is downloaded manually from the NSE website (its API does not allow
automated access) and committed under ``data/reference/``. Only actions that
change the number of shares are used: bonus issues, face-value splits and
consolidations. Dividends, rights issues and demergers are not adjusted; the
README lists this limitation.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("SYMBOL", "PURPOSE", "EX-DATE")
EX_DATE_FORMAT = "%d-%b-%Y"

BONUS_PATTERN = re.compile(r"bonus\s*-?\s*(\d+)\s*:\s*(\d+)", re.IGNORECASE)
# Bonus debentures and bonus preference shares (NCRPS) give holders a bond or
# preference share, not more equity shares, so they never adjust prices.
NON_EQUITY_BONUS_PATTERN = re.compile(
    r"bonus\W*(?:\d+\s*)?(?:debenture|ncrps|preference)", re.IGNORECASE
)
FACE_VALUE_CHANGE_PATTERN = re.compile(
    r"(?:split|sub-division|consolidation).*?"
    r"from\s*(?:rs|re|inr)?\.?\s*(\d+(?:\.\d+)?).*?"
    r"to\s*(?:rs|re|inr)?\.?\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
SHARE_COUNT_KEYWORDS = re.compile(r"bonus|split|sub-division|consolidation", re.I)


class ActionKind(StrEnum):
    """Corporate actions that change the number of shares held."""

    BONUS = "BONUS"
    FACE_VALUE_CHANGE = "FACE_VALUE_CHANGE"


@dataclass(frozen=True)
class CorporateAction:
    """One share-count change, with the factor that makes old prices comparable.

    Prices before ``ex_date`` are multiplied by ``price_factor``. For a 1:1
    bonus the factor is 1/2; for a split from Rs 10 to Rs 2 it is 1/5.
    """

    symbol: str
    ex_date: date
    kind: ActionKind
    price_factor: Fraction


class CorporateActionFormatError(ValueError):
    """The corporate actions file is malformed or a relevant row is unreadable."""


def bonus_price_factor(new_shares: int, held_shares: int) -> Fraction:
    """Price factor for a bonus of ``new_shares`` for every ``held_shares`` held."""
    return Fraction(held_shares, new_shares + held_shares)


def face_value_price_factor(old_face_value: str, new_face_value: str) -> Fraction:
    """Price factor for a face-value change; below 1 for a split, above 1 otherwise."""
    return Fraction(new_face_value) / Fraction(old_face_value)


def parse_purpose(purpose: str) -> list[tuple[ActionKind, Fraction]]:
    """Extract every share-count change described in one NSE purpose text.

    Raises:
        CorporateActionFormatError: The text mentions a bonus or split that
            cannot be read, so silently skipping it would corrupt prices.
    """
    is_non_equity_bonus = NON_EQUITY_BONUS_PATTERN.search(purpose) is not None

    actions: list[tuple[ActionKind, Fraction]] = []
    if not is_non_equity_bonus:
        for new_shares, held_shares in BONUS_PATTERN.findall(purpose):
            factor = bonus_price_factor(int(new_shares), int(held_shares))
            actions.append((ActionKind.BONUS, factor))
    for old_value, new_value in FACE_VALUE_CHANGE_PATTERN.findall(purpose):
        factor = face_value_price_factor(old_value, new_value)
        actions.append((ActionKind.FACE_VALUE_CHANGE, factor))

    is_unread = not actions and not is_non_equity_bonus
    if is_unread and SHARE_COUNT_KEYWORDS.search(purpose):
        raise CorporateActionFormatError(f"Unreadable share-count action: {purpose!r}")
    return actions


def parse_ex_date(text: str, *, purpose: str) -> date:
    """Parse an NSE ex-date such as ``28-Oct-2024``."""
    try:
        return datetime.strptime(text.strip(), EX_DATE_FORMAT).date()
    except ValueError as exc:
        raise CorporateActionFormatError(
            f"Bad ex-date {text!r} for action {purpose!r}"
        ) from exc


def load_corporate_actions(csv_paths: Sequence[Path]) -> list[CorporateAction]:
    """Load share-count actions from one or more NSE corporate actions exports.

    Identical rows are merged: NSE can list an action once per series, and
    exports for overlapping date ranges repeat rows.

    Raises:
        CorporateActionFormatError: Columns are missing, a relevant row is
            unreadable, or the same action appears with conflicting factors.
    """
    if not csv_paths:
        raise CorporateActionFormatError("No corporate actions files were given")

    # NSE limits each export's date range, so several files may cover the period.
    exports: list[pd.DataFrame] = []
    for csv_path in csv_paths:
        # NSE exports start with a byte-order mark, which utf-8-sig removes.
        export = pd.read_csv(
            csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
        )
        export.columns = [str(column).strip().upper() for column in export.columns]
        missing_columns = set(REQUIRED_COLUMNS) - set(export.columns)
        if missing_columns:
            raise CorporateActionFormatError(
                f"Missing columns in {csv_path.name}: {sorted(missing_columns)}"
            )
        exports.append(export[list(REQUIRED_COLUMNS)])
    rows = pd.concat(exports, ignore_index=True)

    factors_by_key: dict[tuple[str, date, ActionKind], Fraction] = {}
    for symbol, purpose, ex_date_text in rows.itertuples(index=False):
        parsed_actions = parse_purpose(str(purpose))
        if not parsed_actions:
            continue
        ex_date = parse_ex_date(str(ex_date_text), purpose=str(purpose))

        for kind, factor in parsed_actions:
            key = (str(symbol).strip(), ex_date, kind)
            # The same action listed twice must agree, or prices would be wrong.
            known_factor = factors_by_key.get(key)
            if known_factor is not None and known_factor != factor:
                raise CorporateActionFormatError(
                    f"Conflicting {kind} factors for {key[0]} on {ex_date}"
                )
            factors_by_key[key] = factor

    return [
        CorporateAction(symbol=symbol, ex_date=ex_date, kind=kind, price_factor=factor)
        for (symbol, ex_date, kind), factor in sorted(factors_by_key.items())
    ]
