"""
Tests for the federated LightGBM core (the files listed in `federated_learning/fedlgbm.py`).

Fast tests use synthetic data. The Flower end-to-end test starts Ray and is skipped unless
RUN_FLOWER_TESTS=1 is set.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.fedlgbm import (  # noqa: E402
    ClientTrainer,
    TrainingConfig,
    TreeGrower,
    bin_column,
    build_fine_grid,
    calibrate_noise,
    edges_from_counts,
)


def _synthetic(n=3000, f=6, k=1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, f)).astype(np.float32) * np.array([1, 10, 100, 1000, 0.01, 5], dtype=np.float32)[:f]
    score = X[:, 0] + 0.002 * X[:, 3] - 0.3 * X[:, 1] / 10
    if k == 1:
        y = (score > 0.5).astype(np.int64)
    else:
        y = np.digitize(score, np.quantile(score, np.linspace(0, 1, k + 1)[1:-1])).astype(np.int64)
    return X, y


def _train(X, y, num_class, cfg, n_clients=3):
    parts = np.array_split(np.arange(len(X)), n_clients)
    clients = [ClientTrainer(X[p], y[p], num_class, seed=i) for i, p in enumerate(parts)]
    grower = TreeGrower([f"f{i}" for i in range(X.shape[1])], num_class, cfg)
    noise = calibrate_noise(cfg, X.shape[1])
    fine = build_fine_grid()
    counts = sum(c.fine_grid_counts(fine, noise["sigma_bins"] / math.sqrt(n_clients)) for c in clients)
    grower.set_bin_edges_from_counts(counts, fine, 3 * noise["sigma_bins"])
    for c in clients:
        c.set_bin_edges(grower.bin_edges, grower.n_bins)
        c.set_class_weights(grower.class_weights)
    for rnd in range(2, grower.num_rounds + 1):
        it, depth = grower.step_of_round(rnd)
        fs = grower.begin_level(it, depth)
        text = grower.model.to_lightgbm_text()
        hists = []
        for c in clients:
            c.sync_global_model(text, grower.model.num_iterations, grower.model.init_score)
            hists.append(c.level_histogram(grower.growing, depth, fs, cfg.sample_rate, cfg.clip_norm, noise["sigma_tree"] / math.sqrt(n_clients)))
        grower.apply_level(depth, fs, np.sum(hists, axis=0))
    return grower, clients


def test_bin_rule_matches_lightgbm_threshold():
    edges = np.array([-1.0, 0.0, 2.5, 10.0])
    x = np.array([-5.0, -1.0, -0.5, 0.0, 2.5, 3.0, 10.0, 11.0])
    b = bin_column(x, edges)
    for split_bin, thr in enumerate(edges):
        assert np.array_equal(b <= split_bin, x <= thr)


def test_fine_grid_is_sorted_and_covers_large_values():
    g = build_fine_grid()
    assert np.all(np.diff(g) > 0)
    assert g[0] < -1e9 and g[-1] > 1e9
    assert 0.0 in g


def test_edges_from_counts_low_cardinality_gets_one_bin_per_value():
    fine = build_fine_grid()
    x = np.repeat([0.0, 1.0, 4.0, 6.0], 50)
    counts = np.bincount(bin_column(x, fine), minlength=len(fine) + 1)[None, :].astype(float)
    edges = edges_from_counts(counts, fine, n_bins=64)[0]
    b = bin_column(x, edges)
    assert len(np.unique(b)) == 4


def test_federated_binary_model_learns_and_exports_to_lightgbm():
    X, y = _synthetic()
    cfg = TrainingConfig(num_iterations=15, max_depth=3, features_per_level=6, n_bins=64)
    grower, clients = _train(X, y, 1, cfg)
    prob = grower.model.predict_proba(X)
    acc = np.mean((prob >= 0.5) == y)
    assert acc > 0.9
    # Clients' locally tracked raw scores agree with the exported LightGBM model.
    booster = grower.model.to_booster()
    c0 = clients[0]
    c0.sync_global_model(grower.model.to_lightgbm_text(), grower.model.num_iterations, grower.model.init_score)
    raw = booster.predict(c0.X, raw_score=True)
    np.testing.assert_allclose(raw, c0.raw_scores[:, 0], atol=1e-9)


def test_federated_multiclass_model_learns():
    X, y = _synthetic(k=3)
    cfg = TrainingConfig(num_iterations=15, max_depth=3, features_per_level=6, n_bins=64)
    grower, _ = _train(X, y, 3, cfg)
    prob = grower.model.predict_proba(X)
    assert prob.shape == (len(X), 3)
    assert np.mean(prob.argmax(1) == y) > 0.8


def test_dp_calibration_meets_target_epsilon():
    for eps in (1.0, 5.0, 10.0):
        cfg = TrainingConfig(num_iterations=20, max_depth=5, target_epsilon=eps)
        n = calibrate_noise(cfg, num_features=31)
        assert n["achieved_epsilon"] <= eps + 1e-6
        assert n["achieved_epsilon"] > 0.95 * eps
        assert n["sigma_tree"] > 0 and n["sigma_bins"] > 0
    assert calibrate_noise(TrainingConfig(target_epsilon=None), 31)["sigma_tree"] == 0.0


def test_one_record_changes_level_histogram_by_at_most_sensitivity():
    X, y = _synthetic(n=200)
    cfg = TrainingConfig(features_per_level=4, clip_norm=1.0)
    fine = build_fine_grid()
    grower = TreeGrower([f"f{i}" for i in range(X.shape[1])], 1, cfg)
    full = ClientTrainer(X, y, 1, seed=0)
    grower.set_bin_edges_from_counts(full.fine_grid_counts(fine, 0.0), fine, 0.0)
    fs = grower.begin_level(0, 0)
    without = ClientTrainer(X[1:], y[1:], 1, seed=0)
    for c in (full, without):
        c.set_bin_edges(grower.bin_edges, grower.n_bins)
        c.sync_global_model("", 0, [3.0])  # large start score -> large raw gradients before clipping
    h1 = full.level_histogram(grower.growing, 0, fs, 1.0, cfg.clip_norm, 0.0)
    h0 = without.level_histogram(grower.growing, 0, fs, 1.0, cfg.clip_norm, 0.0)
    diff = np.linalg.norm((h1 - h0).ravel())
    assert diff <= calibrate_noise(cfg, X.shape[1])["tree_sensitivity"] + 1e-9


@pytest.mark.skipif(os.environ.get("RUN_FLOWER_TESTS") != "1", reason="starts Ray; set RUN_FLOWER_TESTS=1")
def test_flower_simulation_with_secagg_end_to_end():
    from federated_learning.flower_app import RunSpec, run_federated

    cfg = TrainingConfig(num_iterations=3, max_depth=3, target_epsilon=10.0)
    res = run_federated(RunSpec(dataset_id="wustl_ehms", task="binary"), cfg, secure_aggregation=True)
    assert res.model.num_iterations == 3
    assert res.meta["secure_aggregation"].startswith("Flower SecAgg+")
    assert res.meta["differential_privacy"]["achieved_epsilon"] <= 10.0 + 1e-6
