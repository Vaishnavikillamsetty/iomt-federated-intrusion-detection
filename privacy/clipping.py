"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Part of the first privacy idea (noise on finished trees).
NOW:     In the main method, federated_learning/privacy_noise.py is used.

Original notes:
Leaf extraction, symmetric value clamping, and non-leaf topology verification
using the supported LightGBM Booster dump_model() API.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple, Union
import numpy as np
import lightgbm as lgb


@dataclass
class LeafExtractionResult:
    """Structured dynamic leaf metadata extracted from a LightGBM Booster."""
    tree_count: int
    leaves_per_tree: List[int]
    l_total: int
    leaf_coords: List[Tuple[int, int]]
    raw_values: np.ndarray
    raw_min: float
    raw_max: float
    raw_mean: float
    raw_std: float


def _collect_tree_leaves(node: Dict[str, Any], tree_id: int, out: List[Tuple[int, float]]) -> None:
    """Recursively collects (leaf_index, leaf_value) pairs from a single LightGBM tree dict."""
    if "leaf_index" in node and "split_feature" not in node:
        out.append((int(node["leaf_index"]), float(node["leaf_value"])))
        return

    if "left_child" in node:
        _collect_tree_leaves(node["left_child"], tree_id, out)
    if "right_child" in node:
        _collect_tree_leaves(node["right_child"], tree_id, out)


def count_tree_leaves(node: Dict[str, Any]) -> int:
    """Recursively counts terminal leaves in a single tree_structure dictionary."""
    if "leaf_index" in node and "split_feature" not in node:
        return 1
    count = 0
    if "left_child" in node:
        count += count_tree_leaves(node["left_child"])
    if "right_child" in node:
        count += count_tree_leaves(node["right_child"])
    return count


def extract_leaf_structure(booster: lgb.Booster) -> LeafExtractionResult:
    """
    Dynamically extracts tree counts, per-tree leaf counts, L_total = sum(leaves_per_tree),
    canonical (tree_id, leaf_index) coordinates, and raw leaf values via dump_model().
    """
    model_dict = booster.dump_model()
    tree_info = model_dict["tree_info"]
    num_trees = booster.num_trees()
    if len(tree_info) != num_trees:
        raise ValueError(
            f"Tree count mismatch between num_trees()={num_trees} and dump_model()={len(tree_info)}"
        )

    leaves_per_tree: List[int] = []
    leaf_coords: List[Tuple[int, int]] = []
    raw_vals: List[float] = []

    for tree_id, tree_entry in enumerate(tree_info):
        tree_struct = tree_entry["tree_structure"]
        tree_leaves: List[Tuple[int, float]] = []
        _collect_tree_leaves(tree_struct, tree_id, tree_leaves)
        # Canonical ascending order by leaf_index within each tree
        tree_leaves.sort(key=lambda item: item[0])

        leaves_per_tree.append(len(tree_leaves))
        for leaf_idx, leaf_val in tree_leaves:
            if not np.isfinite(leaf_val):
                raise ValueError(f"Non-finite leaf value encountered at tree={tree_id}, leaf={leaf_idx}: {leaf_val}")
            leaf_coords.append((tree_id, leaf_idx))
            raw_vals.append(leaf_val)

    l_total = sum(leaves_per_tree)
    arr = np.asarray(raw_vals, dtype=np.float64)
    if len(arr) != l_total or l_total <= 0:
        raise ValueError(f"Invalid extracted leaf total l_total={l_total}, len(arr)={len(arr)}")

    return LeafExtractionResult(
        tree_count=num_trees,
        leaves_per_tree=leaves_per_tree,
        l_total=l_total,
        leaf_coords=leaf_coords,
        raw_values=arr,
        raw_min=float(np.min(arr)),
        raw_max=float(np.max(arr)),
        raw_mean=float(np.mean(arr)),
        raw_std=float(np.std(arr)),
    )


def clip_leaf_values(
    values: Union[np.ndarray, Sequence[float]],
    c_leaf: float = 2.0,
) -> Tuple[np.ndarray, int]:
    """
    Pure symmetric clamping to [-c_leaf, +c_leaf].
    Decoupled from LightGBM set_leaf_output(), which does not perform clipping itself.
    Returns (clipped_array, clipped_leaf_count).
    """
    if c_leaf <= 0.0:
        raise ValueError(f"Clipping threshold c_leaf must be positive, got {c_leaf}")

    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input leaf values contain NaN or Inf prior to clipping.")

    clipped = np.clip(arr, -float(c_leaf), float(c_leaf))
    clipped_count = int(np.sum(np.abs(clipped - arr) > 0.0))
    return clipped, clipped_count


def _strip_node_leaf_values(node: Dict[str, Any]) -> None:
    """Recursively removes ONLY 'leaf_value' from every leaf node in a tree dict."""
    if "leaf_index" in node and "split_feature" not in node:
        node.pop("leaf_value", None)
        return
    if "left_child" in node:
        _strip_node_leaf_values(node["left_child"])
    if "right_child" in node:
        _strip_node_leaf_values(node["right_child"])


def strip_leaf_values(model_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Returns a deep copy of booster.dump_model() with ONLY 'leaf_value' removed
    from every leaf node across all trees in 'tree_info'.
    """
    stripped = deepcopy(model_dict)
    for tree_entry in stripped.get("tree_info", []):
        if "tree_structure" in tree_entry:
            _strip_node_leaf_values(tree_entry["tree_structure"])
    return stripped


def verify_non_leaf_topology_equal(orig_booster: lgb.Booster, mod_booster: lgb.Booster) -> None:
    """
    Asserts identical tree counts and exact deep equality of the entire dump_model()
    structure after removing only 'leaf_value' from leaf nodes.
    """
    if orig_booster.num_trees() != mod_booster.num_trees():
        raise AssertionError(
            f"Tree count changed: original={orig_booster.num_trees()}, modified={mod_booster.num_trees()}"
        )

    orig_stripped = strip_leaf_values(orig_booster.dump_model())
    mod_stripped = strip_leaf_values(mod_booster.dump_model())
    if orig_stripped != mod_stripped:
        raise AssertionError("Non-leaf dump_model() structure mismatch after leaf modification!")
