"""See through mutual funds to the stocks they hold.

A portfolio holding HDFC Bank directly and four large-cap funds holds HDFC
Bank five times. Look-through adds each fund's weight times its holding weight
to any direct holding of the same stock, using the funds' latest monthly
disclosures. Assets that are not NSE-listed stocks (foreign shares, bonds,
cash) are grouped together so total exposure still adds up to 100%. A fund
with no disclosure on file is kept as one line of its own, so the analysis
still runs and the report can say look-through was not possible for it.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import pandas as pd

from portfolio_intel.analytics.concentration import UNCLASSIFIED_SECTOR

OTHER_ASSETS = "OTHER_ASSETS"
OTHER_ASSETS_NAME = "Foreign shares, bonds and cash"
UNDISCLOSED_FUNDS = "UNDISCLOSED_FUNDS"
UNDISCLOSED_FUNDS_NAME = "Funds without disclosed holdings"
# Look-through lines that are not one NSE stock, with their display names.
NON_STOCK_LINES = {
    OTHER_ASSETS: OTHER_ASSETS_NAME,
    UNDISCLOSED_FUNDS: UNDISCLOSED_FUNDS_NAME,
}
# Labels in sector weights that are not an industry, so never capped or ranked.
NOT_A_SECTOR = frozenset({*NON_STOCK_LINES.values(), UNCLASSIFIED_SECTOR})


@dataclass(frozen=True)
class StockExposure:
    """How much of the portfolio sits in one stock, directly and through funds."""

    symbol: str
    direct_weight: float
    via_funds_weight: float

    @property
    def total_weight(self) -> float:
        return self.direct_weight + self.via_funds_weight


def undisclosed_funds(
    fund_codes: Collection[str], fund_holdings: pd.DataFrame
) -> list[str]:
    """Funds that have no holdings in the disclosure file, sorted."""
    disclosed = set(fund_holdings["scheme_code"])
    return sorted(code for code in fund_codes if code not in disclosed)


def look_through_exposures(
    weights: Mapping[str, float],
    *,
    fund_codes: Collection[str],
    fund_holdings: pd.DataFrame,
    isin_symbols: Mapping[str, str],
) -> list[StockExposure]:
    """True exposure per NSE stock, largest first, plus non-stock lines.

    ``weights`` are portfolio weights per stock symbol or fund scheme code;
    ``fund_codes`` says which identifiers are funds. Foreign shares, bonds and
    cash inside funds form one ``OTHER_ASSETS`` line; funds with no disclosed
    holdings form one ``UNDISCLOSED_FUNDS`` line.
    """
    disclosed = set(fund_holdings["scheme_code"])

    direct: dict[str, float] = {}
    via_funds: dict[str, float] = {}
    for identifier, weight in weights.items():
        if identifier not in fund_codes:
            direct[identifier] = direct.get(identifier, 0.0) + weight
            continue
        if identifier not in disclosed:
            via_funds[UNDISCLOSED_FUNDS] = (
                via_funds.get(UNDISCLOSED_FUNDS, 0.0) + weight
            )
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
