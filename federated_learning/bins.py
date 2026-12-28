"""
PURPOSE: Puts feature values into groups called "bins" (for example "SrcLoad from 100 to 500").
WHY:     LightGBM does not look at every single value. It works with totals per bin.
         Totals from many gateways can be added together, so gateways never share records.
HOW:     1. All gateways use the same fixed fine grid, written in this file.
         2. Each gateway counts how many of its values fall in each fine bin.
         3. The server adds the counts and chooses the final bin borders from the sum.

VIVA: What is a bin?
      A range of values. All values inside the range are treated the same by the tree.
VIVA: Why is the grid fixed, and not made from the data?
      A grid made from the data could tell others something about the patients.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def build_fine_grid(n_edges: int = 8191, log_span: float = 25.0) -> np.ndarray:
    """
    PURPOSE: Makes the fixed list of fine bin borders that every gateway uses.
    HOW:     The borders are close together near 0 and far apart for big numbers
             (a log scale), so one grid fits small values (SpO2) and large ones (SrcLoad).
    OUTPUT:  Sorted borders, from about -e^25 to +e^25.
    """
    positions = np.linspace(-log_span, log_span, n_edges, dtype=np.float64)
    borders = np.sign(positions) * np.expm1(np.abs(positions))
    borders[np.abs(borders) < 1e-12] = 0.0
    return np.unique(borders)


def bin_column(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """
    PURPOSE: Finds the bin number of every value in one column.
    WHY:     "side=left" gives the same rule as LightGBM: a value equal to the border goes left.
    """
    values = np.asarray(values, dtype=np.float64)
    values = np.where(np.isfinite(values), values, 0.0)
    return np.searchsorted(edges, values, side="left")


def bin_features(X: np.ndarray, edges_per_feature: Sequence[np.ndarray]) -> np.ndarray:
    """PURPOSE: Runs bin_column on every column. OUTPUT: a table of bin numbers, same shape as X."""
    X_binned = np.empty(np.shape(X), dtype=np.uint16)
    for column, edges in enumerate(edges_per_feature):
        X_binned[:, column] = bin_column(X[:, column], edges)
    return X_binned


def edges_from_counts(
    counts: np.ndarray, fine_edges: np.ndarray, n_bins: int, min_count: float = 0.0
) -> List[np.ndarray]:
    """
    PURPOSE: Chooses the final bin borders of every feature from the added counts.
    INPUT:   counts     - one row per feature, one number per fine bin (sum of all gateways)
             min_count  - counts up to this size are treated as noise and ignored
    OUTPUT:  One list of borders per feature (at most n_bins - 1 borders).
    HOW:     Few different values -> every value gets its own bin.
             Many different values -> every bin gets about the same number of records.
    """
    all_edges: List[np.ndarray] = []
    for feature_counts in counts:
        feature_counts = np.where(feature_counts > min_count, feature_counts, 0.0)
        used_bins = np.flatnonzero(feature_counts)

        if len(used_bins) <= 1:
            # The feature has only one value, so there is nothing to split.
            all_edges.append(np.array([0.0]))
            continue

        if len(used_bins) <= n_bins - 1:
            chosen = used_bins[:-1]
        else:
            running_total = np.cumsum(feature_counts)
            targets = running_total[-1] * np.arange(1, n_bins) / n_bins
            chosen = np.unique(np.searchsorted(running_total, targets, side="left"))
            chosen = chosen[chosen < used_bins[-1]]

        chosen = np.clip(chosen, 0, len(fine_edges) - 1)
        all_edges.append(np.unique(fine_edges[chosen]))
    return all_edges
