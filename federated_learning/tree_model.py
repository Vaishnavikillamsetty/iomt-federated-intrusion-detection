"""
PURPOSE: Holds the decision trees and saves them as a normal LightGBM model file.
WHY:     The server grows the trees itself, but the finished model must be a standard
         LightGBM file, so that `lightgbm.Booster` can load it on a gateway or in the backend.
HOW:     TreeNode     = one question (or one answer) in a tree
         FedLGBMModel = all trees together, with a function that writes the LightGBM text

VIVA: Is the final model a real LightGBM model?
      Yes. We write the LightGBM text format, and the LightGBM library loads and runs it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import lightgbm as lgb
import numpy as np


@dataclass
class TreeNode:
    """
    PURPOSE: One node of a decision tree.
             A leaf holds an answer (leaf_value).
             A split holds a question: "is this feature <= the threshold?"
    """

    depth: int  # level in the tree; the root is 0
    pos: int  # place in that level, counted from the left
    is_leaf: bool = True
    leaf_value: float = 0.0
    split_feature: int = -1
    split_bin: int = -1
    split_threshold: float = 0.0
    split_gain: float = 0.0
    left: Optional["TreeNode"] = None  # next node when the answer is "yes"
    right: Optional["TreeNode"] = None  # next node when the answer is "no"

    def to_dict(self) -> Dict[str, Any]:
        """PURPOSE: Turns the tree into a small dictionary to send it to the gateways.
        The keys are single letters, because every extra byte is sent in every round."""
        node: Dict[str, Any] = {"d": self.depth, "p": self.pos, "v": self.leaf_value}
        if not self.is_leaf:
            node["f"] = self.split_feature
            node["b"] = self.split_bin
            node["t"] = self.split_threshold
            node["g"] = self.split_gain
            node["l"] = self.left.to_dict()
            node["r"] = self.right.to_dict()
        return node

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TreeNode":
        """PURPOSE: Builds the tree again from the dictionary made by to_dict."""
        node = cls(depth=int(data["d"]), pos=int(data["p"]), leaf_value=float(data["v"]))
        if "f" in data:
            node.is_leaf = False
            node.split_feature = int(data["f"])
            node.split_bin = int(data["b"])
            node.split_threshold = float(data["t"])
            node.split_gain = float(data["g"])
            node.left = cls.from_dict(data["l"])
            node.right = cls.from_dict(data["r"])
        return node

    def frontier(self, depth: int) -> List["TreeNode"]:
        """PURPOSE: Returns the leaves at this level. These are the nodes that can be split next."""
        if self.is_leaf:
            return [self] if self.depth == depth else []
        return self.left.frontier(depth) + self.right.frontier(depth)


def route_rows(root: TreeNode, X_binned: np.ndarray, depth: int) -> np.ndarray:
    """
    PURPOSE: Finds which node of the current level each record reaches.
    OUTPUT:  One node position per record, or -1 if the record already stopped in an earlier leaf.
    """
    position_of_row = np.full(len(X_binned), -1, dtype=np.int64)

    def follow(node: TreeNode, rows: np.ndarray) -> None:
        if len(rows) == 0:
            return
        if node.is_leaf:
            if node.depth == depth:
                position_of_row[rows] = node.pos
            return
        goes_left = X_binned[rows, node.split_feature] <= node.split_bin
        follow(node.left, rows[goes_left])
        follow(node.right, rows[~goes_left])

    follow(root, np.arange(len(X_binned), dtype=np.int64))
    return position_of_row


@dataclass
class FedLGBMModel:
    """PURPOSE: The shared model. Each iteration adds one tree (multiclass: one tree per class)."""

    feature_names: List[str]
    num_class: int  # 1 for Normal/Attack, otherwise the number of classes
    init_score: List[float] = field(default_factory=list)  # starting score before the first tree
    iterations: List[List[TreeNode]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.init_score:
            self.init_score = [0.0] * self.num_class

    @property
    def num_iterations(self) -> int:
        return len(self.iterations)

    def to_lightgbm_text(self) -> str:
        """
        PURPOSE: Writes the whole model in the LightGBM text format.
        HOW:     A header with the model type and feature names, then one block per tree.
        """
        if self.num_class == 1:
            objective = "binary sigmoid:1"
        else:
            objective = f"multiclass num_class:{self.num_class}"
        lines = [
            "tree",
            "version=v4",
            f"num_class={self.num_class}",
            f"num_tree_per_iteration={self.num_class}",
            "label_index=0",
            f"max_feature_idx={len(self.feature_names) - 1}",
            f"objective={objective}",
            "feature_names=" + " ".join(lightgbm_safe_names(self.feature_names)),
            "feature_infos=" + " ".join(["none"] * len(self.feature_names)),
            "",
        ]
        iterations = self.iterations
        if not iterations:
            # LightGBM cannot load a model without trees, so we write trees with a single leaf.
            iterations = [[TreeNode(depth=0, pos=0) for _ in range(self.num_class)]]

        for iteration, trees in enumerate(iterations):
            for class_id, root in enumerate(trees):
                # The starting score is added to the leaves of the first tree of each class.
                start_score = self.init_score[class_id] if iteration == 0 else 0.0
                lines += _tree_to_text(iteration * self.num_class + class_id, root, start_score)
        lines += ["end of trees", ""]
        return "\n".join(lines)

    def to_booster(self) -> lgb.Booster:
        """PURPOSE: Gives the model as a normal LightGBM object that can predict."""
        return lgb.Booster(model_str=self.to_lightgbm_text())

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """OUTPUT: attack probability per record, or one probability per class for multiclass."""
        return np.asarray(self.to_booster().predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


def lightgbm_safe_names(names: Sequence[str]) -> List[str]:
    """PURPOSE: Replaces spaces in feature names, because LightGBM uses spaces between names."""
    return ["_".join(str(name).split()) or f"f{i}" for i, name in enumerate(names)]


def _tree_to_text(tree_index: int, root: TreeNode, start_score: float) -> List[str]:
    """
    PURPOSE: Writes one tree as LightGBM text lines.
    HOW:     LightGBM numbers the splits 0, 1, 2... and the leaves -1, -2, -3...
             So first we collect and number all nodes, then we write one line per property.
    """
    splits: List[TreeNode] = []
    leaves: List[TreeNode] = []
    number_of: Dict[int, int] = {}

    def collect(node: TreeNode) -> None:
        if node.is_leaf:
            leaves.append(node)
            number_of[id(node)] = -len(leaves)
        else:
            number_of[id(node)] = len(splits)
            splits.append(node)
            collect(node.left)
            collect(node.right)

    def join(values) -> str:
        return " ".join(str(value) for value in values)

    collect(root)
    lines = [f"Tree={tree_index}", f"num_leaves={len(leaves)}", "num_cat=0"]
    if splits:
        lines += [
            "split_feature=" + join(node.split_feature for node in splits),
            "split_gain=" + join(float(node.split_gain) for node in splits),
            "threshold=" + join(float(node.split_threshold) for node in splits),
            "decision_type=" + join(2 for _ in splits),  # 2 means "value <= threshold"
            "left_child=" + join(number_of[id(node.left)] for node in splits),
            "right_child=" + join(number_of[id(node.right)] for node in splits),
        ]
    lines += [
        "leaf_value=" + join(float(leaf.leaf_value + start_score) for leaf in leaves),
        "is_linear=0",
        "shrinkage=1",
        "",
        "",
    ]
    return lines


def evaluate_model(model: FedLGBMModel, X: np.ndarray, y: np.ndarray, class_names: Dict[int, str]) -> Dict[str, Any]:
    """
    PURPOSE: Tests the model on records it has not seen in training.
    OUTPUT:  Accuracy, F1 score, ROC-AUC and more (see scores.py).
    """
    from federated_learning.scores import binary_scores, multiclass_scores

    booster = model.to_booster()
    X = np.asarray(X, dtype=np.float32)
    start = time.perf_counter()
    probability = np.asarray(booster.predict(X), dtype=np.float64)
    seconds = time.perf_counter() - start
    if model.num_class == 1:
        return binary_scores(y, probability, seconds)
    return multiclass_scores(y, probability, class_names, seconds)
