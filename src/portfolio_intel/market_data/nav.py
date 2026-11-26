"""Mutual fund NAV history.

NAVs originate from AMFI. AMFI's own history download returns one fund house
at a time in 90-day windows, so full per-scheme histories are read from
mfapi.in, a public mirror of AMFI data. An opt-in integration test checks the
mirror against AMFI's official file.

NAVs are kept as exact Decimal values because units times NAV is a money value.
"""

import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import cast

import pandas as pd

from portfolio_intel.money import parse_decimal

NAV_HISTORY_URL = "https://api.mfapi.in/mf/{scheme_code}"
NAV_DATE_FORMAT = "%d-%m-%Y"


class NavFormatError(ValueError):
    """A NAV response does not have the expected structure or values."""


@dataclass(frozen=True)
class NavHistory:
    """Daily NAVs for one scheme, oldest first."""

    scheme_code: str
    scheme_name: str
    navs: dict[date, Decimal]


def nav_history_url(scheme_code: str) -> str:
    """URL of the full NAV history for an AMFI scheme code."""
    return NAV_HISTORY_URL.format(scheme_code=scheme_code)


def require_object(value: object, *, context: str) -> dict[str, object]:
    """Narrow a decoded JSON value to an object, or raise NavFormatError."""
    if not isinstance(value, dict):
        raise NavFormatError(f"{context}: expected a JSON object")
    # JSON object keys are always strings, so this cast states a known fact.
    return cast(dict[str, object], value)


def parse_nav_history(json_bytes: bytes, *, scheme_code: str) -> NavHistory:
    """Validate and parse an mfapi.in response.

    Raises:
        NavFormatError: The response is not the expected scheme, is empty, or
            contains a malformed date or NAV.
    """
    try:
        payload: object = json.loads(json_bytes)
    except json.JSONDecodeError as exc:
        raise NavFormatError(f"Scheme {scheme_code}: response is not JSON") from exc

    response = require_object(payload, context=f"Scheme {scheme_code} response")
    meta = require_object(response.get("meta"), context=f"Scheme {scheme_code} meta")
    rows = response.get("data")
    if not isinstance(rows, list) or not rows:
        raise NavFormatError(f"Scheme {scheme_code}: no NAV data returned")

    # Guard against a mirror returning a different scheme than requested.
    returned_code = str(meta.get("scheme_code"))
    if returned_code != scheme_code:
        raise NavFormatError(
            f"Requested scheme {scheme_code} but received {returned_code}"
        )

    navs: dict[date, Decimal] = {}
    for item in cast(list[object], rows):
        row = require_object(item, context=f"Scheme {scheme_code} NAV row")
        date_text = str(row.get("date"))
        nav_text = str(row.get("nav"))
        try:
            nav_date = datetime.strptime(date_text, NAV_DATE_FORMAT).date()
            nav = parse_decimal(nav_text)
        except ValueError as exc:  # includes InvalidAmountError
            raise NavFormatError(
                f"Scheme {scheme_code}: bad row {date_text!r} {nav_text!r}"
            ) from exc
        if nav <= 0:
            raise NavFormatError(
                f"Scheme {scheme_code}: non-positive NAV on {nav_date}"
            )
        # A repeated date is harmless only if it repeats the same NAV.
        if navs.get(nav_date, nav) != nav:
            raise NavFormatError(
                f"Scheme {scheme_code}: conflicting NAVs on {nav_date}"
            )
        navs[nav_date] = nav

    return NavHistory(
        scheme_code=scheme_code,
        scheme_name=str(meta.get("scheme_name", "")).strip(),
        navs=dict(sorted(navs.items())),
    )


def to_nav_series(history: NavHistory) -> pd.Series:
    """NAVs as float64 indexed by date, for statistics.

    This is the single boundary where exact Decimal NAVs become float64.
    """
    return pd.Series(
        [float(nav) for nav in history.navs.values()],
        index=list(history.navs),
        name=history.scheme_code,
        dtype="float64",
    )
