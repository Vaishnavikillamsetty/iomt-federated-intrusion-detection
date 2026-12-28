"""
Federated LightGBM core: privacy-preserving histogram boosting for IoMT intrusion detection.

This module holds the learning algorithm that the Flower application
(`federated_learning/flower_app.py`) runs. It has no Flower code, so every step can be
unit-tested in isolation.

How one boosting iteration works
--------------------------------
1. The server broadcasts the current global model as a LightGBM model string.
2. Every client loads it with `lightgbm.Booster`, scores its own telemetry locally and
   computes the gradient / hessian of the LightGBM loss for each record
   (binary log-loss or multiclass softmax).
3. For each level of the new tree(s) the client builds gradient / hessian histograms
   on a fixed public bin grid. These histograms are the model weight adjustments: the
   only thing a client ever shares. Before they leave the device each record's
   contribution is clipped (L2 <= C), records are Poisson-subsampled, Gaussian noise
   is added (Differential Privacy), and Flower's SecAgg+ protocol masks the result so
   the server only learns the sum over all clients (Secure Aggregation).
4. The server picks the best split per node from the summed histograms and sets the
   leaf weights, exactly like LightGBM's histogram algorithm, and appends the tree(s)
   to a standard LightGBM model.

The final model is a normal LightGBM model file that `lightgbm.Booster` loads and runs
on the edge gateway.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np

DEFAULT_DELTA = 1e-5


# ---------------------------------------------------------------------------
# Public, data-independent binning (costs no privacy budget)
# ---------------------------------------------------------------------------

def build_fine_grid(n_edges: int = 8191, log_span: float = 25.0) -> np.ndarray:
    """
    Fixed, data-independent fine grid: uniform steps of ~0.6% in signed-log space
    (sign(x) * log1p(|x|)), covering |x| up to e^25. Every client bins its telemetry on this
    grid for the one-time bin-boundary round, so no raw value ever leaves a client.
    """
    t = np.linspace(-log_span, log_span, n_edges, dtype=np.float64)
    raw = np.sign(t) * np.expm1(np.abs(t))
    raw[np.abs(raw) < 1e-12] = 0.0
    return np.unique(raw)


def bin_column(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin b holds edges[b-1] < x <= edges[b], matching LightGBM's `x <= threshold` rule."""
    x64 = np.asarray(x, dtype=np.float64)
    x64 = np.where(np.isfinite(x64), x64, 0.0)
    return np.searchsorted(edges, x64, side="left")


def bin_features(X: np.ndarray, edges_per_feature: Sequence[np.ndarray]) -> np.ndarray:
    out = np.empty(np.shape(X), dtype=np.uint16)
    for j, edges in enumerate(edges_per_feature):
        out[:, j] = bin_column(X[:, j], edges)
    return out


def edges_from_counts(
    counts: np.ndarray, fine_edges: np.ndarray, n_bins: int, min_count: float = 0.0
) -> List[np.ndarray]:
    """
    Turns the securely aggregated (and, under DP, noised) fine-grid counts into at most
    `n_bins - 1` split thresholds per feature, the way LightGBM builds its bins: every
    occupied value gets its own bin when there are few of them, otherwise equal-frequency
    quantiles are used.
    """
    out: List[np.ndarray] = []
    for f in range(counts.shape[0]):
        c = np.where(counts[f] > min_count, counts[f], 0.0)
        occupied = np.flatnonzero(c)
        if len(occupied) <= 1:
            out.append(np.array([0.0]))
            continue
        if len(occupied) <= n_bins - 1:
            # Upper edge of every occupied fine bin except the last one.
            idx = occupied[:-1]
        else:
            cum = np.cumsum(c)
            targets = cum[-1] * np.arange(1, n_bins) / n_bins
            idx = np.unique(np.searchsorted(cum, targets, side="left"))
            idx = idx[idx < occupied[-1]]
        idx = np.clip(idx, 0, len(fine_edges) - 1)
        out.append(np.unique(fine_edges[idx]))
    return out


# ---------------------------------------------------------------------------
# Tree model and LightGBM export
# ---------------------------------------------------------------------------

@dataclass
class TreeNode:
    depth: int
    pos: int  # index of this node among the 2**depth slots of its level
    is_leaf: bool = True
    leaf_value: float = 0.0
    split_feature: int = -1
    split_bin: int = -1
    split_threshold: float = 0.0
    split_gain: float = 0.0
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"d": self.depth, "p": self.pos, "v": self.leaf_value}
        if not self.is_leaf:
            assert self.left is not None and self.right is not None
            d.update(
                f=self.split_feature,
                b=self.split_bin,
                t=self.split_threshold,
                g=self.split_gain,
                l=self.left.to_dict(),
                r=self.right.to_dict(),
            )
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TreeNode":
        node = cls(depth=int(d["d"]), pos=int(d["p"]), leaf_value=float(d["v"]))
        if "f" in d:
            node.is_leaf = False
            node.split_feature = int(d["f"])
            node.split_bin = int(d["b"])
            node.split_threshold = float(d["t"])
            node.split_gain = float(d["g"])
            node.left = cls.from_dict(d["l"])
            node.right = cls.from_dict(d["r"])
        return node

    def frontier(self, depth: int) -> List["TreeNode"]:
        """Leaves that sit exactly at `depth` (the nodes that may still be split)."""
        if self.is_leaf:
            return [self] if self.depth == depth else []
        assert self.left is not None and self.right is not None
        return self.left.frontier(depth) + self.right.frontier(depth)


def route_rows(root: TreeNode, X_binned: np.ndarray, depth: int) -> np.ndarray:
    """For every row returns the `pos` of the frontier node it reaches at `depth`, or -1."""
    out = np.full(len(X_binned), -1, dtype=np.int64)

    def visit(node: TreeNode, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node.is_leaf:
            if node.depth == depth:
                out[idx] = node.pos
            return
        assert node.left is not None and node.right is not None
        go_left = X_binned[idx, node.split_feature] <= node.split_bin
        visit(node.left, idx[go_left])
        visit(node.right, idx[~go_left])

    visit(root, np.arange(len(X_binned), dtype=np.int64))
    return out


def _tree_to_lightgbm_block(tree_index: int, root: TreeNode, offset: float) -> List[str]:
    internals: List[TreeNode] = []
    leaves: List[TreeNode] = []
    ids: Dict[int, int] = {}

    def visit(node: TreeNode) -> None:
        if node.is_leaf:
            ids[id(node)] = len(leaves)
            leaves.append(node)
        else:
            ids[id(node)] = len(internals)
            internals.append(node)
            assert node.left is not None and node.right is not None
            visit(node.left)
            visit(node.right)

    visit(root)
    block = [f"Tree={tree_index}", f"num_leaves={len(leaves)}", "num_cat=0"]
    if internals:

        def child_ref(c: TreeNode) -> str:
            return str(-1 - ids[id(c)]) if c.is_leaf else str(ids[id(c)])

        block += [
            "split_feature=" + " ".join(str(n.split_feature) for n in internals),
            "split_gain=" + " ".join(repr(float(n.split_gain)) for n in internals),
            "threshold=" + " ".join(repr(float(n.split_threshold)) for n in internals),
            "decision_type=" + " ".join("2" for _ in internals),
            "left_child=" + " ".join(child_ref(n.left) for n in internals),  # type: ignore[arg-type]
            "right_child=" + " ".join(child_ref(n.right) for n in internals),  # type: ignore[arg-type]
        ]
    block += [
        "leaf_value=" + " ".join(repr(float(lf.leaf_value + offset)) for lf in leaves),
        "is_linear=0",
        "shrinkage=1",
        "",
        "",
    ]
    return block


def lightgbm_safe_names(names: Sequence[str]) -> List[str]:
    """LightGBM model files separate feature names by spaces, so spaces become underscores."""
    return ["_".join(str(n).split()) or f"f{i}" for i, n in enumerate(names)]


@dataclass
class FedLGBMModel:
    """A boosted ensemble with one tree per class per iteration, exported as LightGBM text."""

    feature_names: List[str]
    num_class: int  # 1 for binary
    init_score: List[float] = field(default_factory=list)
    iterations: List[List[TreeNode]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.init_score:
            self.init_score = [0.0] * self.num_class

    @property
    def num_iterations(self) -> int:
        return len(self.iterations)

    def to_lightgbm_text(self) -> str:
        k = self.num_class
        objective = "binary sigmoid:1" if k == 1 else f"multiclass num_class:{k}"
        lines = [
            "tree",
            "version=v4",
            f"num_class={k}",
            f"num_tree_per_iteration={k}",
            "label_index=0",
            f"max_feature_idx={len(self.feature_names) - 1}",
            f"objective={objective}",
            "feature_names=" + " ".join(lightgbm_safe_names(self.feature_names)),
            "feature_infos=" + " ".join(["none"] * len(self.feature_names)),
            "",
        ]
        if not self.iterations:
            # LightGBM cannot load a model without trees: emit one constant iteration.
            trees = [[TreeNode(depth=0, pos=0) for _ in range(k)]]
        else:
            trees = self.iterations
        for it, group in enumerate(trees):
            for c, root in enumerate(group):
                offset = self.init_score[c] if it == 0 else 0.0
                lines += _tree_to_lightgbm_block(it * k + c, root, offset)
        lines.append("end of trees")
        lines.append("")
        return "\n".join(lines)

    def to_booster(self) -> lgb.Booster:
        return lgb.Booster(model_str=self.to_lightgbm_text())

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Binary: P(attack) as shape (n,). Multiclass: (n, k) probabilities."""
        return np.asarray(self.to_booster().predict(np.asarray(X, dtype=np.float32)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Client side: local LightGBM scoring + clipped, noised gradient histograms
# ---------------------------------------------------------------------------

class ClientTrainer:
    """Holds one client's local telemetry and computes its private model update."""

    def __init__(self, X: np.ndarray, y: np.ndarray, num_class: int, seed: Optional[int] = None):
        # seed=None takes the DP noise from the operating system. A known seed would let
        # anyone recreate the noise and subtract it, so only tests should pass one.
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.num_class = int(num_class)
        self.n_bins = 0
        self.X_binned: Optional[np.ndarray] = None
        self.raw = np.zeros((len(self.X), self.num_class), dtype=np.float64)
        self.iterations_applied = 0
        self.rng = np.random.default_rng(seed)
        self.class_weights: Optional[np.ndarray] = None

    def set_class_weights(self, weights: Optional[Sequence[float]]) -> None:
        self.class_weights = None if weights is None else np.asarray(weights, dtype=np.float64)

    @property
    def num_samples(self) -> int:
        return int(len(self.X))

    def fine_grid_counts(self, fine_edges: np.ndarray, noise_std: float) -> np.ndarray:
        """
        Bin-boundary round: per-feature record counts on the public fine grid and the label
        counts, plus this client's share of DP noise. Shape (num_features + 1, len(fine_edges) + 1).
        """
        n_fine = len(fine_edges) + 1
        n_feat = self.X.shape[1]
        counts = np.zeros((n_feat + 1, n_fine), dtype=np.float64)
        for j in range(n_feat):
            counts[j] = np.bincount(bin_column(self.X[:, j], fine_edges), minlength=n_fine)
        # Last row: label counts, used for LightGBM's boost-from-average starting score.
        n_labels = max(2, self.num_class)
        counts[n_feat, :n_labels] = np.bincount(self.y, minlength=n_labels)[:n_labels]
        if noise_std > 0.0:
            counts += self.rng.normal(0.0, noise_std, size=counts.shape)
        return counts

    def set_bin_edges(self, edges_per_feature: Sequence[np.ndarray], n_bins: int) -> None:
        self.n_bins = int(n_bins)
        self.X_binned = bin_features(self.X, edges_per_feature)

    def sync_global_model(self, model_text: str, num_iterations: int, init_score: Sequence[float]) -> None:
        """Runs the broadcast LightGBM model locally to refresh this client's raw scores."""
        if num_iterations == 0:
            self.raw[:] = np.asarray(init_score, dtype=np.float64)[None, :]
            self.iterations_applied = 0
            return
        if num_iterations == self.iterations_applied:
            return
        booster = lgb.Booster(model_str=model_text)
        if num_iterations < self.iterations_applied or self.iterations_applied == 0:
            start = 0
            self.raw[:] = 0.0
        else:
            start = self.iterations_applied
        pred = booster.predict(
            self.X, raw_score=True, start_iteration=start, num_iteration=num_iterations - start
        )
        self.raw += np.asarray(pred, dtype=np.float64).reshape(len(self.X), self.num_class)
        self.iterations_applied = num_iterations

    def gradients(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """LightGBM loss gradients / hessians, shape (len(rows), num_class)."""
        f = self.raw[rows]
        if self.num_class == 1:
            p = 1.0 / (1.0 + np.exp(-np.clip(f, -35.0, 35.0)))
            y = self.y[rows].reshape(-1, 1).astype(np.float64)
            g, h = p - y, p * (1.0 - p)
        else:
            f = f - f.max(axis=1, keepdims=True)
            e = np.exp(f)
            p = e / e.sum(axis=1, keepdims=True)
            onehot = np.zeros_like(p)
            onehot[np.arange(len(rows)), self.y[rows]] = 1.0
            g, h = p - onehot, p * (1.0 - p)
        if self.class_weights is not None:
            w = self.class_weights[self.y[rows]][:, None]
            g, h = g * w, h * w
        return g, h

    def level_histogram(
        self,
        trees: Sequence[TreeNode],
        depth: int,
        feature_subset: np.ndarray,
        sample_rate: float,
        clip_norm: float,
        noise_std: float,
    ) -> np.ndarray:
        """
        Model weight adjustment for one tree level: per (tree, node, feature, bin) sums of
        clipped gradient g and scaled hessian 4h, plus this client's share of DP noise.
        Shape: (num_class, 2**depth, len(feature_subset), n_bins, 2).
        """
        if self.X_binned is None:
            raise RuntimeError("Bin edges have not been received yet.")
        k = self.num_class
        n_slots = 2**depth
        k_feat = len(feature_subset)
        hist = np.zeros((k, n_slots, k_feat, self.n_bins, 2), dtype=np.float64)

        if sample_rate >= 1.0:
            rows = np.arange(self.num_samples, dtype=np.int64)
        else:
            rows = np.flatnonzero(self.rng.random(self.num_samples) < sample_rate)

        if len(rows) > 0:
            g, h = self.gradients(rows)
            h4 = 4.0 * h
            # Per-record L2 clipping of the full update vector across all class trees.
            norms = np.sqrt(np.sum(g * g + h4 * h4, axis=1))
            scale = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
            g *= scale[:, None]
            h4 *= scale[:, None]

            bins = self.X_binned[np.ix_(rows, feature_subset)].astype(np.int64)
            feat_off = (np.arange(k_feat, dtype=np.int64) * self.n_bins)[None, :]
            stride = k_feat * self.n_bins
            size = n_slots * stride
            for c in range(k):
                node = route_rows(trees[c], self.X_binned[rows], depth)
                ok = node >= 0
                if not np.any(ok):
                    continue
                flat = (node[ok, None] * stride + feat_off + bins[ok]).ravel()
                hist[c, :, :, :, 0] = np.bincount(
                    flat, weights=np.repeat(g[ok, c], k_feat), minlength=size
                ).reshape(n_slots, k_feat, self.n_bins)
                hist[c, :, :, :, 1] = np.bincount(
                    flat, weights=np.repeat(h4[ok, c], k_feat), minlength=size
                ).reshape(n_slots, k_feat, self.n_bins)

        if noise_std > 0.0:
            hist += self.rng.normal(0.0, noise_std, size=hist.shape)
        return hist


# ---------------------------------------------------------------------------
# Server side: tree growing from the securely aggregated histograms
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    num_iterations: int = 60
    max_depth: int = 4
    learning_rate: float = 0.3
    n_bins: int = 64
    features_per_level: int = 12
    reg_lambda: float = 1.0
    min_child_hess: float = 1.0
    max_abs_leaf: float = 2.0
    clip_norm: float = 1.0
    sample_rate: float = 1.0
    target_epsilon: Optional[float] = None  # None / inf = no DP noise
    class_weighting: str = "sqrt_balanced_multiclass"  # or "none"
    delta: float = DEFAULT_DELTA
    seed: int = 42

    @property
    def dp_enabled(self) -> bool:
        return self.target_epsilon is not None and math.isfinite(self.target_epsilon)

    @property
    def total_steps(self) -> int:
        return self.num_iterations * self.max_depth

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["target_epsilon"] = self.target_epsilon if self.dp_enabled else "inf"
        return d


def _rdp_epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float) -> float:
    """Total epsilon of the bin-boundary release plus all tree-level releases (Opacus RDP)."""
    from opacus.accountants import RDPAccountant

    acc = RDPAccountant()
    acc.history = [(noise_multiplier, 1.0, 1), (noise_multiplier, sample_rate, steps)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(acc.get_epsilon(delta=delta))


@lru_cache(maxsize=64)
def _calibrate(target_epsilon: float, delta: float, sample_rate: float, steps: int) -> Tuple[float, float]:
    lo, hi = 0.05, 1.0
    while _rdp_epsilon(hi, sample_rate, steps, delta) > target_epsilon:
        hi *= 2.0
        if hi > 1e5:
            raise ValueError("Cannot reach target epsilon")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _rdp_epsilon(mid, sample_rate, steps, delta) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi, _rdp_epsilon(hi, sample_rate, steps, delta)


def calibrate_noise(cfg: TrainingConfig, num_features: int) -> Dict[str, float]:
    """
    Gaussian-mechanism noise for every release a client makes, calibrated with Opacus'
    RDP accountant so the whole training run is (target_epsilon, delta)-DP:

    - 1 bin-boundary release (fine-grid counts + label counts): one record changes one
      count in each of the F feature rows and one label count, so the L2 sensitivity is
      sqrt(F + 1).
    - num_iterations * max_depth tree-level releases with Poisson sampling rate q: one
      record changes each of the k_feat feature slices by a vector of norm <= C, so the
      L2 sensitivity is C * sqrt(k_feat).

    Both use the same noise multiplier; the noise std is multiplier * sensitivity.
    """
    k_feat = min(cfg.features_per_level, num_features)
    tree_sens = cfg.clip_norm * math.sqrt(k_feat)
    bin_sens = math.sqrt(num_features + 1)
    if not cfg.dp_enabled:
        return {
            "noise_multiplier": 0.0,
            "achieved_epsilon": float("inf"),
            "tree_sensitivity": tree_sens,
            "bin_sensitivity": bin_sens,
            "sigma_tree": 0.0,
            "sigma_bins": 0.0,
        }
    nm, achieved = _calibrate(float(cfg.target_epsilon), cfg.delta, cfg.sample_rate, cfg.total_steps)
    return {
        "noise_multiplier": nm,
        "achieved_epsilon": achieved,
        "tree_sensitivity": tree_sens,
        "bin_sensitivity": bin_sens,
        "sigma_tree": nm * tree_sens,
        "sigma_bins": nm * bin_sens,
    }


class TreeGrower:
    """Server-side LightGBM-style histogram tree construction from aggregated sums only."""

    def __init__(self, feature_names: Sequence[str], num_class: int, cfg: TrainingConfig):
        self.cfg = cfg
        self.bin_edges: List[np.ndarray] = []
        self.n_bins = cfg.n_bins
        self.num_features = len(feature_names)
        self.model = FedLGBMModel(feature_names=list(feature_names), num_class=num_class)
        self.growing: List[TreeNode] = []
        self.class_weights: Optional[List[float]] = None
        self.rng = np.random.default_rng(cfg.seed * 7919 + 11)

    @property
    def num_class(self) -> int:
        return self.model.num_class

    @property
    def num_rounds(self) -> int:
        """Round 1 agrees on bin boundaries; every later round grows one tree level."""
        return 1 + self.cfg.total_steps

    def step_of_round(self, server_round: int) -> Tuple[int, int]:
        """Maps a tree-growing federated round (>= 2) to (iteration, depth)."""
        r = server_round - 2
        return r // self.cfg.max_depth, r % self.cfg.max_depth

    def set_bin_edges_from_counts(self, counts: np.ndarray, fine_edges: np.ndarray, min_count: float) -> None:
        """Uses the aggregated bin-round release: bin boundaries plus boost-from-average start score."""
        label_counts = np.maximum(counts[-1], 1.0)
        if self.num_class == 1:
            p = float(label_counts[1] / (label_counts[0] + label_counts[1]))
            self.model.init_score = [math.log(p / (1.0 - p))]
        else:
            freq = label_counts[: self.num_class] / label_counts[: self.num_class].sum()
            self.model.init_score = [float(v) for v in np.log(freq)]
            if self.cfg.class_weighting == "sqrt_balanced_multiclass":
                # Rare attack families (e.g. MitM, data injection) get more weight. Computed only
                # from the already-released noisy label counts, so it costs no extra privacy.
                w = np.sqrt(1.0 / (self.num_class * freq))
                self.class_weights = [float(v) for v in w / w.max()]
        self.bin_edges = edges_from_counts(counts[:-1], fine_edges, self.cfg.n_bins, min_count=min_count)
        self.n_bins = max(len(e) for e in self.bin_edges) + 1
        self._valid_bins = np.zeros((self.num_features, self.n_bins - 1), dtype=bool)
        for f, e in enumerate(self.bin_edges):
            self._valid_bins[f, : len(e)] = True

    def begin_level(self, iteration: int, depth: int) -> np.ndarray:
        if depth == 0:
            self.growing = [TreeNode(depth=0, pos=0) for _ in range(self.num_class)]
        k_feat = min(self.cfg.features_per_level, self.num_features)
        return np.sort(self.rng.choice(self.num_features, size=k_feat, replace=False)).astype(np.int64)

    def apply_level(self, depth: int, feature_subset: np.ndarray, agg_hist: np.ndarray) -> None:
        """Splits every frontier node of every class tree using the aggregated histograms."""
        cfg = self.cfg
        lam, min_h, lr = cfg.reg_lambda, cfg.min_child_hess, cfg.learning_rate
        last_level = depth == cfg.max_depth - 1

        def leaf(g: float, h: float) -> float:
            return float(np.clip(-lr * g / (max(h, 0.0) + lam), -cfg.max_abs_leaf, cfg.max_abs_leaf))

        for c, root in enumerate(self.growing):
            for node in root.frontier(depth):
                gh = agg_hist[c, node.pos]  # (k_feat, n_bins, 2)
                g_bins = gh[:, :, 0]
                h_bins = np.maximum(gh[:, :, 1] / 4.0, 0.0)
                # Node totals: average over feature slices (each slice sums the same records).
                g_tot = float(np.mean(g_bins.sum(axis=1)))
                h_tot = float(np.mean(h_bins.sum(axis=1)))
                if depth == 0:
                    node.leaf_value = leaf(g_tot, h_tot)
                if h_tot < 2.0 * min_h:
                    continue
                g_l = np.cumsum(g_bins[:, :-1], axis=1)
                h_l = np.cumsum(h_bins[:, :-1], axis=1)
                g_r = g_bins.sum(axis=1, keepdims=True) - g_l
                h_r = h_bins.sum(axis=1, keepdims=True) - h_l
                g_p = g_bins.sum(axis=1, keepdims=True)
                h_p = h_bins.sum(axis=1, keepdims=True)
                gain = g_l**2 / (h_l + lam) + g_r**2 / (h_r + lam) - g_p**2 / (h_p + lam)
                valid = (h_l >= min_h) & (h_r >= min_h) & self._valid_bins[feature_subset]
                gain = np.where(valid, gain, -np.inf)
                f_pos, b = np.unravel_index(int(np.argmax(gain)), gain.shape)
                best = float(gain[f_pos, b])
                if not np.isfinite(best) or best <= 1e-9:
                    continue
                node.is_leaf = False
                node.split_feature = int(feature_subset[f_pos])
                node.split_bin = int(b)
                node.split_threshold = float(self.bin_edges[node.split_feature][b])
                node.split_gain = best
                node.left = TreeNode(depth=depth + 1, pos=2 * node.pos, leaf_value=leaf(g_l[f_pos, b], h_l[f_pos, b]))
                node.right = TreeNode(depth=depth + 1, pos=2 * node.pos + 1, leaf_value=leaf(g_r[f_pos, b], h_r[f_pos, b]))

        if last_level:
            self.model.iterations.append(self.growing)
            self.growing = []

    def growing_payload(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.growing]


def evaluate_model(model: FedLGBMModel, X: np.ndarray, y: np.ndarray, class_names: Dict[int, str]) -> Dict[str, Any]:
    """Accuracy / F1 / ROC-AUC etc. using the same metric code as the centralized baselines."""
    import time

    from federated_learning.multi_dataset import _compute_binary_metrics, _compute_multiclass_metrics

    booster = model.to_booster()
    X32 = np.asarray(X, dtype=np.float32)
    t0 = time.perf_counter()
    prob = np.asarray(booster.predict(X32), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    if model.num_class == 1:
        return _compute_binary_metrics(y, prob, elapsed)
    return _compute_multiclass_metrics(y, prob, class_names, elapsed)
