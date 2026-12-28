"""
PURPOSE: The work of the central server: it grows the LightGBM trees from the added totals.
WHY:     The server never sees a record. The sum of the gateway tables is enough to choose
         the best question for every tree node, the same way LightGBM does it.
HOW:     Round 1            - choose the bin borders and the starting score
         Every later round  - grow one level of the current tree

VIVA: How does the server choose the best question (split)?
      It tries every feature and every bin border, and takes the one with the highest gain.
VIVA: What is gain?
      How much better the model becomes if this question is asked at this node.
VIVA: Why one round per tree level?
      The next level depends on the questions of the level above, so it needs new totals.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from federated_learning.bins import edges_from_counts
from federated_learning.settings import TrainingConfig
from federated_learning.tree_model import FedLGBMModel, TreeNode


class TreeGrower:
    """PURPOSE: Builds the shared model step by step from the totals of all gateways."""

    def __init__(self, feature_names: Sequence[str], num_class: int, cfg: TrainingConfig):
        self.cfg = cfg
        self.num_features = len(feature_names)
        self.model = FedLGBMModel(feature_names=list(feature_names), num_class=num_class)
        self.growing: List[TreeNode] = []  # the tree(s) being grown now, one per class
        self.random = np.random.default_rng(cfg.seed * 7919 + 11)  # only picks features, never noise

        # These are filled in round 1.
        self.n_bins = cfg.n_bins
        self.bin_edges: List[np.ndarray] = []
        self.class_weights: Optional[List[float]] = None
        self._real_border: Optional[np.ndarray] = None

    @property
    def num_class(self) -> int:
        return self.model.num_class

    @property
    def num_rounds(self) -> int:
        """Round 1 for the bins, then one round for every tree level."""
        return 1 + self.cfg.total_steps

    def step_of_round(self, server_round: int) -> Tuple[int, int]:
        """PURPOSE: Tells which tree and which level belong to this round (round 2 = tree 0, level 0)."""
        step = server_round - 2
        return step // self.cfg.max_depth, step % self.cfg.max_depth

    # ----- Round 1 -----

    def set_bin_edges_from_counts(self, counts: np.ndarray, fine_edges: np.ndarray, min_count: float) -> None:
        """
        PURPOSE: Uses the added counts of round 1 to prepare the training.
        INPUT:   counts - one row per feature, and a last row with the label counts
        HOW:     1. starting score and class weights from the label counts
                 2. final bin borders from the feature counts
        """
        self._set_start_score(np.maximum(counts[-1], 1.0))
        self.bin_edges = edges_from_counts(counts[:-1], fine_edges, self.cfg.n_bins, min_count=min_count)
        self.n_bins = max(len(edges) for edges in self.bin_edges) + 1

        # Features can have different numbers of borders. This table marks the real ones.
        self._real_border = np.zeros((self.num_features, self.n_bins - 1), dtype=bool)
        for feature, edges in enumerate(self.bin_edges):
            self._real_border[feature, : len(edges)] = True

    def _set_start_score(self, label_counts: np.ndarray) -> None:
        """
        PURPOSE: Starts the model from the share of each class, not from zero.
        WHY:     Most records are Normal. A model that starts with this fact learns faster.
        """
        if self.num_class == 1:
            attack_share = float(label_counts[1] / (label_counts[0] + label_counts[1]))
            self.model.init_score = [math.log(attack_share / (1.0 - attack_share))]
            return

        counts = label_counts[: self.num_class]
        class_share = counts / counts.sum()
        self.model.init_score = [float(value) for value in np.log(class_share)]
        if self.cfg.class_weighting == "sqrt_balanced_multiclass":
            # Rare attack types get more weight. This uses only the counts that already have
            # noise, so it does not use any extra privacy budget.
            weights = np.sqrt(1.0 / (self.num_class * class_share))
            self.class_weights = [float(value) for value in weights / weights.max()]

    # ----- Every later round -----

    def begin_level(self, iteration: int, depth: int) -> np.ndarray:
        """
        PURPOSE: Starts a new tree when depth is 0, and picks the random features for this level.
        WHY:     Fewer features per level means less noise is needed for the same epsilon.
        OUTPUT:  The sorted numbers of the chosen features.
        """
        if depth == 0:
            self.growing = [TreeNode(depth=0, pos=0) for _ in range(self.num_class)]
        how_many = min(self.cfg.features_per_level, self.num_features)
        chosen = self.random.choice(self.num_features, size=how_many, replace=False)
        return np.sort(chosen).astype(np.int64)

    def apply_level(self, depth: int, feature_subset: np.ndarray, summed_histogram: np.ndarray) -> None:
        """
        PURPOSE: Splits every node of the current level, using the sum of all gateways.
        INPUT:   summed_histogram - table with the shape (class, node, feature, bin, 2)
        """
        for class_id, root in enumerate(self.growing):
            for node in root.frontier(depth):
                self._split_node(node, feature_subset, summed_histogram[class_id, node.pos])

        tree_is_complete = depth == self.cfg.max_depth - 1
        if tree_is_complete:
            self.model.iterations.append(self.growing)
            self.growing = []

    def _split_node(self, node: TreeNode, feature_subset: np.ndarray, node_histogram: np.ndarray) -> None:
        """
        PURPOSE: Finds the best question for one node and creates its two children.
        INPUT:   node_histogram - table with the shape (feature, bin, 2)
        HOW:     1. get the gradient and hessian totals of the node
                 2. stop if the node has too little data
                 3. for every border: totals of the left side and the right side
                 4. calculate the gain of every border and take the best one
        """
        gradient = node_histogram[:, :, 0]
        hessian = np.maximum(node_histogram[:, :, 1] / 4.0, 0.0)  # undo the x 4 from the gateway

        # Every feature row adds up the same records, so we take the average of the rows.
        node_gradient = float(np.mean(gradient.sum(axis=1)))
        node_hessian = float(np.mean(hessian.sum(axis=1)))
        if node.depth == 0:
            node.leaf_value = self._leaf_value(node_gradient, node_hessian)
        if node_hessian < 2.0 * self.cfg.min_child_hess:
            return

        total_gradient = gradient.sum(axis=1, keepdims=True)
        total_hessian = hessian.sum(axis=1, keepdims=True)
        left_gradient = np.cumsum(gradient[:, :-1], axis=1)
        left_hessian = np.cumsum(hessian[:, :-1], axis=1)
        right_gradient = total_gradient - left_gradient
        right_hessian = total_hessian - left_hessian

        reg_lambda = self.cfg.reg_lambda
        gain = (
            left_gradient**2 / (left_hessian + reg_lambda)
            + right_gradient**2 / (right_hessian + reg_lambda)
            - total_gradient**2 / (total_hessian + reg_lambda)
        )
        allowed = (
            (left_hessian >= self.cfg.min_child_hess)
            & (right_hessian >= self.cfg.min_child_hess)
            & self._real_border[feature_subset]
        )
        gain = np.where(allowed, gain, -np.inf)

        row, border = np.unravel_index(int(np.argmax(gain)), gain.shape)
        best_gain = float(gain[row, border])
        if not np.isfinite(best_gain) or best_gain <= 1e-9:
            return  # no question helps, so the node stays a leaf

        node.is_leaf = False
        node.split_feature = int(feature_subset[row])
        node.split_bin = int(border)
        node.split_threshold = float(self.bin_edges[node.split_feature][border])
        node.split_gain = best_gain
        node.left = TreeNode(
            depth=node.depth + 1,
            pos=2 * node.pos,
            leaf_value=self._leaf_value(left_gradient[row, border], left_hessian[row, border]),
        )
        node.right = TreeNode(
            depth=node.depth + 1,
            pos=2 * node.pos + 1,
            leaf_value=self._leaf_value(right_gradient[row, border], right_hessian[row, border]),
        )

    def _leaf_value(self, gradient: float, hessian: float) -> float:
        """
        PURPOSE: Calculates the answer of a leaf with the LightGBM formula.
        HOW:     -learning_rate x gradient / (hessian + reg_lambda), kept inside a fixed limit.
        """
        value = -self.cfg.learning_rate * gradient / (max(hessian, 0.0) + self.cfg.reg_lambda)
        return float(np.clip(value, -self.cfg.max_abs_leaf, self.cfg.max_abs_leaf))

    def growing_payload(self) -> List[Dict[str, Any]]:
        """PURPOSE: The unfinished tree(s) as dictionaries, ready to send to the gateways."""
        return [tree.to_dict() for tree in self.growing]
