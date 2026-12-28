"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: First trial of trees with privacy noise.
NOW:     In the main method, the main method starts in fedlgbm.py.

Original notes:
Federated Differentially-Private Histogram Gradient Boosted Decision Trees (Step 3).

Combines:
1. Shared public multi-resolution bin edges (zero extra privacy budget).
2. Flower multi-round histogram strategy (`FedDPHistogramStrategy`) + `DPHistogramFlowerClient`.
3. Pairwise X25519 Secure Aggregation (`federated_learning/secagg.py`): server receives ONLY
   masked uint64 field shares whose pairwise masks cancel upon aggregate summation.
4. Per-sample (g, 4h) L2 clipping + Gaussian noise + Poisson record subsampling accounted
   rigorously via Opacus `RDPAccountant` (`delta = 1e-5`).
5. Standard LightGBM-compatible model text export (`export_to_lightgbm_text`), verified
   against pure-Python tree evaluation.
"""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import flwr as fl
import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.common import FitRes, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

from federated_learning.secagg import SecAggSession
from federated_learning.server import MockClientProxy

DEFAULT_DELTA = 1e-5


def build_public_bin_edges(n_bins: int = 32, clip_bound: float = 12.0) -> np.ndarray:
    """
    Constructs data-independent multi-scale `sinh` bin edges (zero privacy cost).
    Dense near zero (resolves z-score clustering in [-0.3, +0.3] for heavy-tailed
    network flow timing/byte features) while covering [-clip_bound, +clip_bound].
    """
    if n_bins < 8:
        raise ValueError("n_bins must be >= 8")
    n_edges = n_bins - 1
    # Sinh warp spreads resolution logarithmically from +/-0.025 around 0 out to +/-clip_bound
    s_max = math.asinh(clip_bound / 0.25)
    grid = np.linspace(-s_max, s_max, n_edges, dtype=np.float64)
    edges = 0.25 * np.sinh(grid)
    return np.unique(edges)


@dataclass
class TreeNode:
    node_id: int
    depth: int
    is_leaf: bool = True
    leaf_value: float = 0.0
    leaf_hess: float = 0.0
    split_feature: int = -1
    split_threshold: float = 0.0
    split_bin_idx: int = -1
    split_gain: float = 0.0
    left_child: Optional["TreeNode"] = None
    right_child: Optional["TreeNode"] = None


def _collect_nodes_dfs(root: TreeNode) -> Tuple[List[TreeNode], List[TreeNode]]:
    internals: List[TreeNode] = []
    leaves: List[TreeNode] = []

    def visit(node: TreeNode) -> None:
        if node.is_leaf:
            node.node_id = len(leaves)
            leaves.append(node)
        else:
            node.node_id = len(internals)
            internals.append(node)
            assert node.left_child is not None and node.right_child is not None
            visit(node.left_child)
            visit(node.right_child)

    visit(root)
    return internals, leaves


class DPGrowableEnsemble:
    """Standard decision-tree ensemble grown from noisy aggregated histograms."""

    def __init__(
        self,
        feature_names: Sequence[str],
        learning_rate: float = 0.12,
        base_score_logit: float = 0.0,
    ):
        self.feature_names = list(feature_names)
        self.learning_rate = float(learning_rate)
        self.base_score_logit = float(base_score_logit)
        self.trees: List[TreeNode] = []

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        scores = np.full(len(X), self.base_score_logit, dtype=np.float64)
        for root in self.trees:
            for row_i in range(len(X)):
                scores[row_i] += self._eval_tree_row(root, X[row_i])
        return scores

    def predict_raw_fast(self, X: np.ndarray) -> np.ndarray:
        scores = np.full(len(X), self.base_score_logit, dtype=np.float64)
        for root in self.trees:
            self._add_tree_vec(root, X, np.arange(len(X), dtype=np.int64), scores)
        return scores

    @staticmethod
    def _eval_tree_row(node: TreeNode, x: np.ndarray) -> float:
        cur = node
        while not cur.is_leaf:
            if x[cur.split_feature] <= cur.split_threshold:
                assert cur.left_child is not None
                cur = cur.left_child
            else:
                assert cur.right_child is not None
                cur = cur.right_child
        return cur.leaf_value

    def _add_tree_vec(self, node: TreeNode, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node.is_leaf:
            out[idx] += node.leaf_value
            return
        mask = X[idx, node.split_feature] <= node.split_threshold
        assert node.left_child is not None and node.right_child is not None
        self._add_tree_vec(node.left_child, X, idx[mask], out)
        self._add_tree_vec(node.right_child, X, idx[~mask], out)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_raw_fast(X)
        clipped = np.clip(logits, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def route_to_depth_nodes(self, X: np.ndarray, tree_idx: int, frontier_node_ids: List[int]) -> np.ndarray:
        """Maps each row of X to index in `frontier_node_ids`, or -1 if already in a finished leaf."""
        root = self.trees[tree_idx]
        id_to_pos = {id(n): pos for pos, n in enumerate(self._frontier_nodes_ref(root, frontier_node_ids))}
        out = np.full(len(X), -1, dtype=np.int32)
        self._route_vec(root, X, np.arange(len(X), dtype=np.int64), id_to_pos, out)
        return out

    @staticmethod
    def _frontier_nodes_ref(root: TreeNode, target_depth: int) -> List[TreeNode]:
        nodes: List[TreeNode] = []

        def dfs(n: TreeNode) -> None:
            if n.is_leaf and n.depth == target_depth:
                nodes.append(n)
            elif not n.is_leaf:
                if n.left_child:
                    dfs(n.left_child)
                if n.right_child:
                    dfs(n.right_child)

        dfs(root)
        return nodes

    def _route_vec(
        self,
        node: TreeNode,
        X: np.ndarray,
        idx: np.ndarray,
        node_pos: Dict[int, int],
        out: np.ndarray,
    ) -> None:
        if len(idx) == 0:
            return
        if id(node) in node_pos:
            out[idx] = node_pos[id(node)]
            return
        if node.is_leaf:
            return
        mask = X[idx, node.split_feature] <= node.split_threshold
        if node.left_child:
            self._route_vec(node.left_child, X, idx[mask], node_pos, out)
        if node.right_child:
            self._route_vec(node.right_child, X, idx[~mask], node_pos, out)

    def export_to_lightgbm_text(self) -> str:
        """Exports the learned tree ensemble into LightGBM v4 model text format."""
        lines: List[str] = [
            "tree",
            "version=v4",
            "num_class=1",
            "num_tree_per_iteration=1",
            "label_index=0",
            f"max_feature_idx={len(self.feature_names) - 1}",
            "objective=binary sigmoid:1",
            "feature_names=" + " ".join(self.feature_names),
            "feature_infos=" + " ".join(["none"] * len(self.feature_names)),
            "",
        ]
        for t_idx, root in enumerate(self.trees):
            internals, leaves = _collect_nodes_dfs(root)
            block: List[str] = [f"Tree={t_idx}", f"num_leaves={len(leaves)}", "num_cat=0"]
            if not internals:
                leaf_val = leaves[0].leaf_value + (self.base_score_logit if t_idx == 0 else 0.0)
                block.extend(
                    [
                        "leaf_value=" + repr(float(leaf_val)),
                        "is_linear=0",
                        "shrinkage=1",
                        "",
                    ]
                )
            else:
                split_feat = " ".join(str(n.split_feature) for n in internals)
                split_gain = " ".join(repr(float(n.split_gain)) for n in internals)
                thresh = " ".join(repr(float(n.split_threshold)) for n in internals)
                dec_type = " ".join("2" for _ in internals)
                left_c = " ".join(
                    str(-1 - n.left_child.node_id) if n.left_child.is_leaf else str(n.left_child.node_id)
                    for n in internals
                )
                right_c = " ".join(
                    str(-1 - n.right_child.node_id) if n.right_child.is_leaf else str(n.right_child.node_id)
                    for n in internals
                )
                leaf_vals = [
                    lf.leaf_value + (self.base_score_logit if t_idx == 0 else 0.0)
                    for lf in leaves
                ]
                leaf_str = " ".join(repr(float(v)) for v in leaf_vals)
                block.extend(
                    [
                        f"split_feature={split_feat}",
                        f"split_gain={split_gain}",
                        f"threshold={thresh}",
                        f"decision_type={dec_type}",
                        f"left_child={left_c}",
                        f"right_child={right_c}",
                        f"leaf_value={leaf_str}",
                        "is_linear=0",
                        "shrinkage=1",
                        "",
                    ]
                )
            lines.extend(block)
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes full ensemble structure for Flower server->client parameter broadcast."""
        def _ser_node(n: TreeNode) -> Dict[str, Any]:
            d: Dict[str, Any] = {
                "node_id": n.node_id,
                "depth": n.depth,
                "is_leaf": n.is_leaf,
                "leaf_value": n.leaf_value,
                "leaf_hess": n.leaf_hess,
                "split_feature": n.split_feature,
                "split_threshold": n.split_threshold,
                "split_bin_idx": n.split_bin_idx,
                "split_gain": n.split_gain,
            }
            if n.left_child is not None:
                d["left"] = _ser_node(n.left_child)
            if n.right_child is not None:
                d["right"] = _ser_node(n.right_child)
            return d

        return {
            "feature_names": self.feature_names,
            "learning_rate": self.learning_rate,
            "base_score_logit": self.base_score_logit,
            "trees": [_ser_node(t) for t in self.trees],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DPGrowableEnsemble":
        """Reconstructs broadcasted ensemble structure on Flower client."""
        def _deser_node(d: Dict[str, Any]) -> TreeNode:
            node = TreeNode(
                node_id=int(d["node_id"]),
                depth=int(d["depth"]),
                is_leaf=bool(d["is_leaf"]),
                leaf_value=float(d["leaf_value"]),
                leaf_hess=float(d["leaf_hess"]),
                split_feature=int(d["split_feature"]),
                split_threshold=float(d["split_threshold"]),
                split_bin_idx=int(d["split_bin_idx"]),
                split_gain=float(d["split_gain"]),
            )
            if "left" in d:
                node.left_child = _deser_node(d["left"])
            if "right" in d:
                node.right_child = _deser_node(d["right"])
            return node

        ens = cls(
            feature_names=payload["feature_names"],
            learning_rate=float(payload["learning_rate"]),
            base_score_logit=float(payload["base_score_logit"]),
        )
        ens.trees = [_deser_node(t) for t in payload["trees"]]
        return ens


@lru_cache(maxsize=64)
def _cached_opacus_calibration(
    target_epsilon: float,
    delta: float,
    sample_rate: float,
    total_steps: int,
) -> Tuple[float, float]:
    """Cached Opacus `get_noise_multiplier` + `RDPAccountant.get_epsilon` verification."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nm = float(
            get_noise_multiplier(
                target_epsilon=float(target_epsilon),
                target_delta=float(delta),
                sample_rate=float(sample_rate),
                steps=int(total_steps),
                accountant="rdp",
            )
        )
        acc = RDPAccountant()
        acc.history = [(nm, float(sample_rate), int(total_steps))]
        achieved = float(acc.get_epsilon(delta=float(delta)))
    return nm, achieved


def calibrate_noise_multiplier_opacus(
    target_epsilon: Optional[float],
    delta: float,
    sample_rate: float,
    total_steps: int,
) -> Tuple[float, float]:
    """
    Uses Opacus `get_noise_multiplier` and `RDPAccountant` to find the noise multiplier
    (sigma / Delta_2) whose cumulative (epsilon, delta)-DP guarantee does not exceed
    `target_epsilon`. When `target_epsilon` is None or inf, returns `(0.0, float('inf'))`.
    """
    if target_epsilon is None or not math.isfinite(target_epsilon):
        return 0.0, float("inf")
    if target_epsilon <= 0.0:
        raise ValueError(f"target_epsilon must be positive, got {target_epsilon}")
    return _cached_opacus_calibration(
        float(target_epsilon), float(delta), float(sample_rate), int(total_steps)
    )


class DPHistogramFlowerClient(fl.client.NumPyClient):
    """
    Flower client that pre-bins local data on public bin edges, computes clipped (g, 4h)
    histograms for sampled features on Poisson-subsampled rows, adds calibrated local Gaussian
    noise share, and masks the tensor with pairwise X25519 SecAgg before sending to server.
    """

    def __init__(
        self,
        client_id: int,
        X_local: np.ndarray,
        y_local: np.ndarray,
        bin_edges: np.ndarray,
        secagg_session: SecAggSession,
        neg_weight: float = 0.25,
        pos_weight: float = 1.0,
        clip_norm: float = 1.0,
        random_state: int = 42,
    ):
        self.client_id = int(client_id)
        self.X_local = np.asarray(X_local, dtype=np.float64)
        self.y_local = np.asarray(y_local, dtype=np.int32)
        self.bin_edges = np.asarray(bin_edges, dtype=np.float64)
        self.n_bins = len(self.bin_edges) + 1
        # Precompute bin index matrix [N_k, F] once (immutable feature lookup)
        self.X_binned = np.empty(self.X_local.shape, dtype=np.int32)
        for j in range(self.X_local.shape[1]):
            self.X_binned[:, j] = np.searchsorted(self.bin_edges, self.X_local[:, j], side="right")

        self.secagg = secagg_session
        self.neg_weight = float(neg_weight)
        self.pos_weight = float(pos_weight)
        self.sample_weights = np.where(self.y_local == 1, self.pos_weight, self.neg_weight).astype(np.float64)
        self.clip_norm = float(clip_norm)
        self.rng = np.random.default_rng(random_state + 101 * self.client_id)
        self.num_samples = int(len(self.X_local))
        # Incremental boosting predictions and per-sample leaf assignment maintained per tree
        self.cur_logits: np.ndarray = np.empty(0, dtype=np.float64)

    def reset_logits(self, base_score_logit: float) -> None:
        self.cur_logits = np.full(self.num_samples, float(base_score_logit), dtype=np.float64)

    def update_logits_from_tree(self, tree_root: TreeNode) -> None:
        """Updates cached local raw logits in O(N_local) when a tree finishes."""
        idx = np.arange(self.num_samples, dtype=np.int64)
        self._apply_tree_vec(tree_root, idx)

    def _apply_tree_vec(self, node: TreeNode, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node.is_leaf:
            self.cur_logits[idx] += node.leaf_value
            return
        mask = self.X_local[idx, node.split_feature] <= node.split_threshold
        assert node.left_child is not None and node.right_child is not None
        self._apply_tree_vec(node.left_child, idx[mask])
        self._apply_tree_vec(node.right_child, idx[~mask])

    def compute_masked_level_histogram(
        self,
        ensemble: DPGrowableEnsemble,
        tree_idx: int,
        depth: int,
        feature_subset: np.ndarray,
        sample_rate: float,
        sigma_local_g: float,
        round_id: int,
        step_id: int,
    ) -> Tuple[np.ndarray, int]:
        """Builds clipped + local-DP-noised + SecAgg-masked (n_nodes, K_feat, n_bins, 2) share."""
        frontier = DPGrowableEnsemble._frontier_nodes_ref(ensemble.trees[tree_idx], depth)
        n_nodes = len(frontier)
        k_feat = len(feature_subset)

        # Poisson subsampling across local partition
        if sample_rate >= 1.0:
            kept_idx = np.arange(self.num_samples, dtype=np.int64)
        else:
            kept_idx = np.where(self.rng.random(self.num_samples) < sample_rate)[0]

        hist = np.zeros((n_nodes, k_feat, self.n_bins, 2), dtype=np.float64)
        if len(kept_idx) > 0:
            X_sub = self.X_local[kept_idx]
            node_assign = ensemble.route_to_depth_nodes(X_sub, tree_idx, depth)
            valid_pos = np.where(node_assign >= 0)[0]
            if len(valid_pos) > 0:
                rows = kept_idx[valid_pos]
                nodes = node_assign[valid_pos]
                logits = self.cur_logits[rows]
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))
                w = self.sample_weights[rows]
                g = w * (probs - self.y_local[rows])
                # Note h4 = 4*w*p*(1-p) scaled conservatively with g in L2 ball
                h4 = 4.0 * w * probs * (1.0 - probs)

                # Explicit per-sample L2 clipping of (g_i, h4_i) <= clip_norm
                norms = np.hypot(g, h4)
                scale = np.minimum(1.0, self.clip_norm / np.maximum(norms, 1e-12))
                g_clip = g * scale
                h4_clip = h4 * scale

                # Vectorized histogram accumulation over (node, k_feat, bin)
                bins_mat = self.X_binned[np.ix_(rows, feature_subset)]  # [M, k_feat]
                stride_node = k_feat * self.n_bins
                flat_bins = (
                    nodes[:, None] * stride_node
                    + np.arange(k_feat, dtype=np.int64)[None, :] * self.n_bins
                    + bins_mat
                ).ravel()
                g_rep = np.repeat(g_clip, k_feat)
                h_rep = np.repeat(h4_clip, k_feat)
                total_slots = n_nodes * k_feat * self.n_bins
                hist[:, :, :, 0] = np.bincount(flat_bins, weights=g_rep, minlength=total_slots).reshape(
                    n_nodes, k_feat, self.n_bins
                )
                hist[:, :, :, 1] = np.bincount(flat_bins, weights=h_rep, minlength=total_slots).reshape(
                    n_nodes, k_feat, self.n_bins
                )

        if sigma_local_g > 0.0:
            hist = hist + self.rng.normal(0.0, sigma_local_g, size=hist.shape)

        masked_share = self.secagg.mask_client_tensor(
            self.client_id,
            hist,
            round_id=round_id,
            step_id=step_id,
        )
        return masked_share, len(kept_idx)

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        return []

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """
        Standard Flower `NumPyClient.fit` entry point:
        Decodes the server-broadcast ensemble JSON from `parameters[0]`, computes this
        client's Poisson-subsampled, per-record clipped, DP-noised, SecAgg-masked
        histogram share, and returns ONLY the masked uint64 array.
        """
        tree_idx = int(config["tree_idx"])
        depth = int(config["depth"])
        feature_subset = np.asarray(json.loads(str(config["feature_subset_json"])), dtype=np.int64)
        sample_rate = float(config["sample_rate"])
        sigma_local_g = float(config["sigma_local_g"])
        round_id = int(config["round_id"])
        step_id = int(config["step_id"])

        ens_payload = json.loads(parameters[0].tobytes().decode("utf-8"))
        ensemble = DPGrowableEnsemble.from_dict(ens_payload)
        if depth == 0:
            if tree_idx == 0:
                self.reset_logits(ensemble.base_score_logit)
            elif len(ensemble.trees) >= 2:
                self.update_logits_from_tree(ensemble.trees[-2])

        share, kept_count = self.compute_masked_level_histogram(
            ensemble=ensemble,
            tree_idx=tree_idx,
            depth=depth,
            feature_subset=feature_subset,
            sample_rate=sample_rate,
            sigma_local_g=sigma_local_g,
            round_id=round_id,
            step_id=step_id,
        )
        return [share], int(kept_count), {"client_id": self.client_id}


class FedDPHistogramStrategy(fl.server.strategy.Strategy):
    """
    Flower Strategy performing SecAgg masked histogram aggregation and DP tree growing.
    Does not access any client's raw data or individual cleartext histogram.
    """

    def __init__(
        self,
        feature_names: Sequence[str],
        bin_edges: np.ndarray,
        num_clients: int = 3,
        max_depth: int = 2,
        n_trees: int = 16,
        features_per_level: int = 8,
        learning_rate: float = 0.18,
        reg_lambda: float = 5.0,
        min_child_hess: float = 8.0,
        base_score_logit: float = -1.2,
    ):
        super().__init__()
        self.feature_names = list(feature_names)
        self.bin_edges = np.asarray(bin_edges, dtype=np.float64)
        self.n_bins = len(self.bin_edges) + 1
        self.num_clients = num_clients
        self.max_depth = max_depth
        self.n_trees = n_trees
        self.features_per_level = min(features_per_level, len(self.feature_names))
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.min_child_hess = min_child_hess
        self.ensemble = DPGrowableEnsemble(
            feature_names=self.feature_names,
            learning_rate=self.learning_rate,
            base_score_logit=base_score_logit,
        )
        self.total_comm_bytes = 0
        self._pending_step: Optional[Dict[str, Any]] = None

    def initialize_parameters(self, client_manager):
        payload = json.dumps(self.ensemble.to_dict()).encode("utf-8")
        return ndarrays_to_parameters([np.frombuffer(payload, dtype=np.uint8)])

    def configure_fit(self, server_round, parameters, client_manager):
        if self._pending_step is None:
            return []
        fit_ins = fl.common.FitIns(parameters, dict(self._pending_step["config"]))
        clients = client_manager.sample(num_clients=self.num_clients, min_num_clients=self.num_clients)
        return [(c, fit_ins) for c in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Receives ONLY SecAgg-masked uint64 shares from clients via Flower `FitRes`,
        recovers the aggregate histogram sum, splits frontier nodes at current depth,
        and returns updated ensemble parameters for broadcast.
        """
        if self._pending_step is None:
            raise ValueError("No pending level configuration set on FedDPHistogramStrategy.")
        if failures:
            raise RuntimeError(f"Flower client failure during DP round {server_round}: {failures}")

        tree_idx = int(self._pending_step["tree_idx"])
        depth = int(self._pending_step["depth"])
        feature_subset = np.asarray(self._pending_step["feature_subset"], dtype=np.int64)
        masked_shares = [parameters_to_ndarrays(fit_res.parameters)[0] for _, fit_res in results]

        self.aggregate_and_split_level(
            tree_idx=tree_idx,
            depth=depth,
            feature_subset=feature_subset,
            masked_shares=masked_shares,
        )
        payload = json.dumps(self.ensemble.to_dict()).encode("utf-8")
        return ndarrays_to_parameters([np.frombuffer(payload, dtype=np.uint8)]), {
            "server_round": int(server_round),
            "total_comm_kb": round(self.total_comm_bytes / 1024.0, 2),
        }

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}

    def evaluate(self, server_round, parameters):
        return None

    def aggregate_and_split_level(
        self,
        tree_idx: int,
        depth: int,
        feature_subset: np.ndarray,
        masked_shares: List[np.ndarray],
    ) -> None:
        """Aggregates SecAgg masked shares (server sees only the sum) and splits frontier nodes."""
        frontier = DPGrowableEnsemble._frontier_nodes_ref(self.ensemble.trees[tree_idx], depth)
        shape = (len(frontier), len(feature_subset), self.n_bins, 2)
        for sh in masked_shares:
            self.total_comm_bytes += int(np.asarray(sh).nbytes)

        agg_hist = SecAggSession.aggregate_masked_shares(masked_shares, shape)

        for n_idx, node in enumerate(frontier):
            best_gain = 0.0
            best_feat = -1
            best_bin = -1
            best_stats: Optional[Tuple[float, float, float, float]] = None

            # Use one feature's summed (G, H) estimate or average across queried features for parent norm
            node_g_hist = agg_hist[n_idx, :, :, 0]
            node_h_hist = np.maximum(0.0, agg_hist[n_idx, :, :, 1] / 4.0)

            for f_pos, feat_idx in enumerate(feature_subset):
                g_bins = node_g_hist[f_pos]
                h_bins = node_h_hist[f_pos]
                g_tot = float(np.sum(g_bins))
                h_tot = float(np.sum(h_bins))
                if h_tot < 2.0 * self.min_child_hess:
                    continue
                parent_score = (g_tot * g_tot) / (h_tot + self.reg_lambda)

                g_left_cum = np.cumsum(g_bins[:-1])
                h_left_cum = np.cumsum(h_bins[:-1])
                g_right_cum = g_tot - g_left_cum
                h_right_cum = h_tot - h_left_cum

                valid = (h_left_cum >= self.min_child_hess) & (h_right_cum >= self.min_child_hess)
                if not np.any(valid):
                    continue

                gains = (
                    (g_left_cum * g_left_cum) / (h_left_cum + self.reg_lambda)
                    + (g_right_cum * g_right_cum) / (h_right_cum + self.reg_lambda)
                    - parent_score
                )
                gains = np.where(valid, gains, -np.inf)
                b_star = int(np.argmax(gains))
                gain_star = float(gains[b_star])
                if gain_star > best_gain:
                    best_gain = gain_star
                    best_feat = int(feat_idx)
                    best_bin = b_star
                    best_stats = (
                        float(g_left_cum[b_star]),
                        float(h_left_cum[b_star]),
                        float(g_right_cum[b_star]),
                        float(h_right_cum[b_star]),
                    )

            if best_feat < 0 or best_stats is None or best_gain <= 1e-6:
                continue

            g_l, h_l, g_r, h_r = best_stats
            # Denoised leaf values clipped for gradient stability (post-processing!)
            raw_val_l = -self.learning_rate * (g_l / (max(self.min_child_hess, h_l) + self.reg_lambda))
            raw_val_r = -self.learning_rate * (g_r / (max(self.min_child_hess, h_r) + self.reg_lambda))
            val_l = float(np.clip(raw_val_l, -0.5, 0.5))
            val_r = float(np.clip(raw_val_r, -0.5, 0.5))

            node.is_leaf = False
            node.split_feature = best_feat
            node.split_bin_idx = best_bin
            node.split_threshold = float(self.bin_edges[best_bin])
            node.split_gain = best_gain
            node.left_child = TreeNode(
                node_id=0,
                depth=node.depth + 1,
                is_leaf=True,
                leaf_value=val_l,
                leaf_hess=h_l,
            )
            node.right_child = TreeNode(
                node_id=0,
                depth=node.depth + 1,
                is_leaf=True,
                leaf_value=val_r,
                leaf_hess=h_r,
            )


def run_dp_federated_gbdt(
    client_partitions: List[Tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
    target_epsilon: Optional[float],
    delta: float = DEFAULT_DELTA,
    seed: int = 42,
    n_trees: int = 30,
    max_depth: int = 3,
    features_per_level: int = 4,
    sample_rate: float = 0.35,
    learning_rate: float = 0.18,
    neg_weight: float = 0.35,
    pos_weight: float = 1.0,
    clip_norm: float = 1.0,
    n_bins: int = 20,
) -> Tuple[DPGrowableEnsemble, Dict[str, Any]]:
    """
    Executes SecAgg + DP Federated Histogram GBDT through `FedDPHistogramStrategy`
    and `DPHistogramFlowerClient` across `client_partitions` [(X_k, y_k), ...], tracking
    exact cumulative (epsilon, delta)-DP via Opacus `RDPAccountant`.
    """
    n_clients = len(client_partitions)
    total_steps = n_trees * max_depth
    q_eff = 1.0 if (target_epsilon is None or not math.isfinite(target_epsilon)) else float(sample_rate)

    noise_multiplier, achieved_eps = calibrate_noise_multiplier_opacus(
        target_epsilon=target_epsilon,
        delta=delta,
        sample_rate=q_eff,
        total_steps=total_steps,
    )

    delta2_level = clip_norm * math.sqrt(min(features_per_level, len(feature_names)))
    sigma_total = noise_multiplier * delta2_level
    sigma_local = sigma_total / math.sqrt(n_clients) if sigma_total > 0.0 else 0.0

    bin_edges = build_public_bin_edges(n_bins=n_bins, clip_bound=12.0)
    secagg_session = SecAggSession(list(range(n_clients)))

    # Conservative public prior logit ~ -1.2 for unbalanced IDS baseline
    strategy = FedDPHistogramStrategy(
        feature_names=feature_names,
        bin_edges=bin_edges,
        num_clients=n_clients,
        max_depth=max_depth,
        n_trees=n_trees,
        features_per_level=features_per_level,
        learning_rate=learning_rate,
        reg_lambda=6.0 if sigma_total > 0 else 2.0,
        min_child_hess=10.0 if sigma_total > 0 else 3.0,
        base_score_logit=-1.2,
    )

    clients = [
        DPHistogramFlowerClient(
            client_id=cid,
            X_local=X_k,
            y_local=y_k,
            bin_edges=bin_edges,
            secagg_session=secagg_session,
            neg_weight=neg_weight,
            pos_weight=pos_weight,
            clip_norm=clip_norm,
            random_state=seed,
        )
        for cid, (X_k, y_k) in enumerate(client_partitions)
    ]

    server_rng = np.random.default_rng(seed * 997 + 13)
    n_features = len(feature_names)
    t_start = time.perf_counter()
    server_round = 0

    for t_idx in range(n_trees):
        root = TreeNode(node_id=0, depth=0, is_leaf=True, leaf_value=0.0)
        strategy.ensemble.trees.append(root)
        for depth in range(max_depth):
            server_round += 1
            feat_sub = np.sort(
                server_rng.choice(n_features, size=min(features_per_level, n_features), replace=False)
            )
            broadcast_bytes = json.dumps(strategy.ensemble.to_dict()).encode("utf-8")
            broadcast_nd = [np.frombuffer(broadcast_bytes, dtype=np.uint8)]
            fit_config = {
                "tree_idx": int(t_idx),
                "depth": int(depth),
                "feature_subset_json": json.dumps([int(x) for x in feat_sub]),
                "sample_rate": float(q_eff),
                "sigma_local_g": float(sigma_local),
                "round_id": int(t_idx),
                "step_id": int(depth),
            }
            strategy._pending_step = {
                "tree_idx": int(t_idx),
                "depth": int(depth),
                "feature_subset": feat_sub,
                "config": fit_config,
            }

            client_results: List[Tuple[ClientProxy, FitRes]] = []
            for client in clients:
                c_ndarrays, n_examples, c_metrics = client.fit(broadcast_nd, fit_config)
                fit_res = FitRes(
                    status=fl.common.Status(fl.common.Code.OK, "Success"),
                    parameters=ndarrays_to_parameters(c_ndarrays),
                    num_examples=n_examples,
                    metrics=c_metrics,
                )
                client_results.append((MockClientProxy(cid=str(client.client_id)), fit_res))

            strategy.aggregate_fit(server_round=server_round, results=client_results, failures=[])

    train_sec = time.perf_counter() - t_start
    meta = {
        "target_epsilon": float(target_epsilon) if (target_epsilon is not None and math.isfinite(target_epsilon)) else "inf",
        "achieved_epsilon": float(achieved_eps) if math.isfinite(achieved_eps) else "inf",
        "delta": float(delta),
        "accountant": "opacus.accountants.RDPAccountant",
        "noise_multiplier": float(noise_multiplier),
        "level_l2_sensitivity": float(delta2_level),
        "sigma_total": float(sigma_total),
        "sigma_local_per_client": float(sigma_local),
        "clip_norm_C": float(clip_norm),
        "sample_rate_q": float(q_eff),
        "n_trees": int(n_trees),
        "max_depth": int(max_depth),
        "total_steps": int(total_steps),
        "features_per_level": int(min(features_per_level, n_features)),
        "n_bins": int(len(bin_edges) + 1),
        "secagg_protocol": "Pairwise X25519 + SHA-256 CTR over Z_{2^61-1}",
        "communication_kb": float(round(strategy.total_comm_bytes / 1024.0, 2)),
        "training_time_sec": float(train_sec),
    }
    return strategy.ensemble, meta
