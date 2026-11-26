"""How stocks move together, and how that changes in a crisis.

scipy's clustering functions ship without type information, so calls into them
carry narrow, named suppressions (AGENTS.md section 11.2).
"""

from typing import cast

import numpy as np
import pandas as pd
from scipy.cluster import hierarchy  # pyright: ignore[reportMissingTypeStubs]
from scipy.spatial.distance import squareform


def average_pairwise_correlation(returns: pd.DataFrame) -> float:
    """Mean correlation over all distinct pairs of columns (diagonal excluded).

    Raises:
        ValueError: Fewer than two columns, so there is no pair to average.
    """
    if returns.shape[1] < 2:
        raise ValueError("Average pairwise correlation needs at least two columns")
    correlation = returns.corr().to_numpy()
    upper_triangle = correlation[np.triu_indices_from(correlation, k=1)]
    return float(upper_triangle.mean())


def correlation_distance(correlation: pd.DataFrame) -> pd.DataFrame:
    """Distance sqrt((1 - rho) / 2): 0 for perfectly correlated, 1 for opposite."""
    return ((1 - correlation) / 2) ** 0.5


def cluster_order(correlation: pd.DataFrame) -> list[str]:
    """Column order that places stocks which move together next to each other.

    Uses average-linkage hierarchical clustering on the correlation distance.
    """
    distance = correlation_distance(correlation).to_numpy(copy=True)
    np.fill_diagonal(distance, 0.0)
    tree = hierarchy.linkage(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        squareform(distance, checks=False), method="average"
    )
    leaf_order = hierarchy.leaves_list(tree)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType, reportUnknownArgumentType]
    positions = cast(list[int], leaf_order.tolist())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    return [str(correlation.columns[position]) for position in positions]


def correlation_clusters(
    correlation: pd.DataFrame, *, minimum_correlation: float
) -> list[list[str]]:
    """Group columns whose returns move together into independent bets.

    Average-linkage clustering is cut where the average correlation between two
    groups falls below ``minimum_correlation``. Groups are returned largest
    first, members in input order.
    """
    if correlation.shape[0] < 2:
        return [[str(column) for column in correlation.columns]]
    distance = correlation_distance(correlation).to_numpy(copy=True)
    np.fill_diagonal(distance, 0.0)
    tree = hierarchy.linkage(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        squareform(distance, checks=False), method="average"
    )
    cut_distance = float(np.sqrt((1 - minimum_correlation) / 2))
    labels = hierarchy.fcluster(  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        tree,  # pyright: ignore[reportUnknownArgumentType]
        t=cut_distance,
        criterion="distance",
    )
    label_list = cast(list[int], labels.tolist())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

    groups: dict[int, list[str]] = {}
    for column, label in zip(correlation.columns, label_list, strict=True):
        groups.setdefault(label, []).append(str(column))
    return sorted(groups.values(), key=len, reverse=True)
