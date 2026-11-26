"""See through mutual funds to the stocks they hold.

A portfolio holding HDFC Bank directly and four large-cap funds holds HDFC
Bank five times. Look-through adds each fund's weight times its holding weight
to any direct holding of the same stock, using the funds' latest monthly
disclosures. Assets that are not NSE-listed stocks (foreign shares, bonds,
cash) are grouped together so total exposure still adds up to 100%.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import pandas as pd

OTHER_ASSETS = "OTHER_ASSETS"
OTHER_ASSETS_NAME = "Foreign shares, bonds and cash"


@dataclass(frozen=True)
class StockExposure:
    """How much of the portfolio sits in one stock, directly and through funds."""

    symbol: str
    direct_weight: float
    via_funds_weight: float

    @property
    def total_weight(self) -> float:
        return self.direct_weight + self.via_funds_weight


class MissingFundHoldingsError(LookupError):
    """A fund in the portfolio has no holdings in the disclosure file."""


def look_through_exposures(
    weights: Mapping[str, float],
    *,
    fund_codes: Collection[str],
    fund_holdings: pd.DataFrame,
    isin_symbols: Mapping[str, str],
) -> list[StockExposure]:
    """True exposure per NSE stock, largest first, plus one ``OTHER_ASSETS`` line.

    ``weights`` are portfolio weights per stock symbol or fund scheme code;
    ``fund_codes`` says which identifiers are funds.

    Raises:
        MissingFundHoldingsError: A fund has no rows in ``fund_holdings``.
    """
    disclosed = set(fund_holdings["scheme_code"])
    missing = sorted(
        code for code in fund_codes if code in weights and code not in disclosed
    )
    if missing:
        raise MissingFundHoldingsError(f"No holdings disclosed for funds: {missing}")

    direct: dict[str, float] = {}
    via_funds: dict[str, float] = {}
    for identifier, weight in weights.items():
        if identifier not in fund_codes:
            direct[identifier] = direct.get(identifier, 0.0) + weight
            continue

        # Spread the fund's weight over what it holds; the undisclosed rest is cash.
        rows = fund_holdings[fund_holdings["scheme_code"] == identifier]
        uninvested = 1.0 - float(rows["weight"].sum())
        via_funds[OTHER_ASSETS] = via_funds.get(OTHER_ASSETS, 0.0) + weight * uninvested
        for isin, holding_weight in zip(rows["isin"], rows["weight"], strict=True):
            symbol = isin_symbols.get(str(isin), OTHER_ASSETS)
            via_funds[symbol] = via_funds.get(symbol, 0.0) + weight * float(
                holding_weight
            )

    exposures = [
        StockExposure(symbol, direct.get(symbol, 0.0), via_funds.get(symbol, 0.0))
        for symbol in set(direct) | set(via_funds)
    ]
    exposures.sort(key=lambda exposure: exposure.total_weight, reverse=True)
    return exposures


def fund_overlap(
    fund_holdings: pd.DataFrame, first_code: str, second_code: str
) -> float:
    """Share of assets two funds hold in common: the sum of the smaller weight per stock.

    0 means no stock in common; 1 means identical portfolios.
    """
    first = (
        fund_holdings[fund_holdings["scheme_code"] == first_code]
        .groupby("isin")["weight"]
        .sum()
    )
    second = (
        fund_holdings[fund_holdings["scheme_code"] == second_code]
        .groupby("isin")["weight"]
        .sum()
    )
    common = first.index.intersection(second.index)
    return float(pd.concat([first[common], second[common]], axis=1).min(axis=1).sum())


def fund_overlap_matrix(fund_holdings: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    """Pairwise overlap between funds, with 1 on the diagonal."""
    matrix = pd.DataFrame(1.0, index=codes, columns=codes)
    for row_position, first_code in enumerate(codes):
        for second_code in codes[row_position + 1 :]:
            overlap = fund_overlap(fund_holdings, first_code, second_code)
            matrix.loc[first_code, second_code] = overlap
            matrix.loc[second_code, first_code] = overlap
    return matrix
