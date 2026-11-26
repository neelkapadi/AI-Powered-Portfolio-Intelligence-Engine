from datetime import date
from fractions import Fraction
from pathlib import Path

import pytest

from portfolio_intel.market_data.corporate_actions import (
    ActionKind,
    CorporateAction,
    CorporateActionFormatError,
    load_corporate_actions,
    parse_purpose,
)

HEADER = "SYMBOL,COMPANY NAME,SERIES,PURPOSE,FACE VALUE,EX-DATE,RECORD DATE\n"
SPLIT_10_TO_2 = (
    "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share"
)


@pytest.mark.parametrize(
    ("purpose", "expected"),
    [
        ("Bonus 1:1", [(ActionKind.BONUS, Fraction(1, 2))]),
        ("Bonus 4:1", [(ActionKind.BONUS, Fraction(1, 5))]),
        ("Bonus 1:3", [(ActionKind.BONUS, Fraction(3, 4))]),
        (SPLIT_10_TO_2, [(ActionKind.FACE_VALUE_CHANGE, Fraction(1, 5))]),
        (
            "Face Value Split (Sub-Division) - From Re 1/- Per Share To Re 0.50/- "
            "Per Share",
            [(ActionKind.FACE_VALUE_CHANGE, Fraction(1, 2))],
        ),
        (
            "Consolidation Of Shares From Rs 2/- Per Share To Rs 10/- Per Share",
            [(ActionKind.FACE_VALUE_CHANGE, Fraction(5))],
        ),
        ("Bonus- 1:2", [(ActionKind.BONUS, Fraction(2, 3))]),
        ("Scheme Of Arangement- Bonus - 1 Debenture For 1 Equity Share Held", []),
        ("Scheme Of Arrangement - Bonus Ncrps 4:1", []),
        ("Dividend - Rs 10 Per Share", []),
        ("Annual General Meeting", []),
    ],
)
def test_purpose_text_is_converted_to_price_factors(
    purpose: str, expected: list[tuple[ActionKind, Fraction]]
) -> None:
    actions = parse_purpose(purpose)

    assert actions == expected


def test_purpose_with_bonus_and_split_yields_both_actions() -> None:
    purpose = (
        "Bonus 4:1 / Face Value Split (Sub-Division) - From Rs 2/- Per Share "
        "To Re 1/- Per Share"
    )

    actions = parse_purpose(purpose)

    assert actions == [
        (ActionKind.BONUS, Fraction(1, 5)),
        (ActionKind.FACE_VALUE_CHANGE, Fraction(1, 2)),
    ]


def test_unreadable_share_count_action_raises() -> None:
    with pytest.raises(CorporateActionFormatError, match="Unreadable"):
        parse_purpose("Bonus issue - ratio to be announced")


def test_file_is_loaded_merging_duplicates_and_ignoring_dividends(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "actions.csv"
    csv_path.write_text(
        HEADER
        + 'RELIANCE,Reliance,EQ,"Bonus 1:1",10,28-Oct-2024,28-Oct-2024\n'
        + 'RELIANCE,Reliance,BE,"Bonus 1:1",10,28-Oct-2024,28-Oct-2024\n'
        + 'TCS,TCS,EQ,"Dividend - Rs 10 Per Share",1,16-Jan-2025,16-Jan-2025\n'
        + f'DRREDDY,Dr Reddy,EQ,"{SPLIT_10_TO_2}",5,28-Oct-2024,28-Oct-2024\n',
        encoding="utf-8",
    )

    actions = load_corporate_actions([csv_path])

    assert actions == [
        CorporateAction(
            "DRREDDY", date(2024, 10, 28), ActionKind.FACE_VALUE_CHANGE, Fraction(1, 5)
        ),
        CorporateAction(
            "RELIANCE", date(2024, 10, 28), ActionKind.BONUS, Fraction(1, 2)
        ),
    ]


def test_conflicting_duplicate_action_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "actions.csv"
    csv_path.write_text(
        HEADER
        + 'RELIANCE,Reliance,EQ,"Bonus 1:1",10,28-Oct-2024,\n'
        + 'RELIANCE,Reliance,EQ,"Bonus 2:1",10,28-Oct-2024,\n',
        encoding="utf-8",
    )

    with pytest.raises(CorporateActionFormatError, match="Conflicting"):
        load_corporate_actions([csv_path])


def test_bad_ex_date_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "actions.csv"
    csv_path.write_text(
        HEADER + 'RELIANCE,Reliance,EQ,"Bonus 1:1",10,2024/10/28,\n', encoding="utf-8"
    )

    with pytest.raises(CorporateActionFormatError, match="Bad ex-date"):
        load_corporate_actions([csv_path])


def test_overlapping_exports_are_merged_into_one_action(tmp_path: Path) -> None:
    row = 'RELIANCE,Reliance,EQ,"Bonus 1:1",10,28-Oct-2024,\n'
    first_export, second_export = tmp_path / "2024a.csv", tmp_path / "2024b.csv"
    first_export.write_text(HEADER + row, encoding="utf-8")
    second_export.write_text(HEADER + row, encoding="utf-8")

    actions = load_corporate_actions([first_export, second_export])

    assert actions == [
        CorporateAction(
            "RELIANCE", date(2024, 10, 28), ActionKind.BONUS, Fraction(1, 2)
        )
    ]


def test_no_export_files_raises() -> None:
    with pytest.raises(CorporateActionFormatError, match="No corporate actions"):
        load_corporate_actions([])


def test_missing_columns_raise(tmp_path: Path) -> None:
    csv_path = tmp_path / "actions.csv"
    csv_path.write_text("SYMBOL,PURPOSE\nRELIANCE,Bonus 1:1\n", encoding="utf-8")

    with pytest.raises(CorporateActionFormatError, match="Missing columns"):
        load_corporate_actions([csv_path])
