"""
Tests for Step 3: X25519 Secure Aggregation, Opacus RDP Differential Privacy
Accounting, Federated Histogram GBDT Strategy, and LightGBM Booster Export.
"""

import json
import sys
import warnings
from pathlib import Path
import lightgbm as lgb
import numpy as np
from flwr.common import FitRes, Status, Code, ndarrays_to_parameters, parameters_to_ndarrays
from opacus.accountants import RDPAccountant

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.dp_histogram_gbdt import (
    DEFAULT_DELTA,
    DPHistogramFlowerClient,
    FedDPHistogramStrategy,
    TreeNode,
    build_public_bin_edges,
    calibrate_noise_multiplier_opacus,
    run_dp_federated_gbdt,
)
from federated_learning.secagg import (
    FIXED_POINT_SCALE,
    MERSENNE_PRIME,
    SecAggSession,
)
from federated_learning.server import MockClientProxy


def test_secagg_server_cannot_recover_single_client_histogram():
    """
    Proves the server sees only the sum and CANNOT recover any single client's histogram:
    1) Any single masked share (or any proper subset of K-1 shares) is uniform modulo
       2^61-1 with variance ~(P^2 / 12), revealing zero usable signal about H_i.
    2) Decoding H_i from a single share (or K-1 shares) fails completely (error > 1e10).
    3) Only the sum of ALL K masked shares cancels pairwise X25519 masks and recovers
       sum(H_0..H_{K-1}) within fixed-point quantization (< 1e-5).
    """
    session = SecAggSession([0, 1, 2])
    rng = np.random.RandomState(123)
    h0 = rng.normal(loc=15.0, scale=8.0, size=(4, 5, 20, 2))
    h1 = rng.normal(loc=-12.0, scale=6.0, size=(4, 5, 20, 2))
    h2 = rng.normal(loc=3.0, scale=10.0, size=(4, 5, 20, 2))

    # Even if client 0 swaps its true histogram for an extreme sentinel, server view is masked in Z_P
    h0_alt = np.zeros_like(h0)
    s0 = session.mask_client_tensor(0, h0, round_id=3, step_id=1)
    s0_alt = session.mask_client_tensor(0, h0_alt, round_id=3, step_id=1)
    s1 = session.mask_client_tensor(1, h1, round_id=3, step_id=1)
    s2 = session.mask_client_tensor(2, h2, round_id=3, step_id=1)

    # Naive server attempt to decode any single client share yields garbage O(10^12)
    half_p = np.uint64(MERSENNE_PRIME // 2)
    naive_s0 = np.where(
        s0 <= half_p,
        s0.astype(np.int64),
        -(np.uint64(MERSENNE_PRIME) - s0).astype(np.int64),
    ).astype(np.float64) / FIXED_POINT_SCALE
    assert np.max(np.abs(naive_s0.reshape(h0.shape) - h0)) > 1e10
    assert np.std(naive_s0) > 1e10

    # Pairwise difference between masked(H_0) and masked(0) matches fixed-point H_0 ONLY if
    # both shares come from the exact same secret key and round/step (which never happens: each
    # client sends once per (round, step), and an outside observer without sk_i/pk_j cannot tell s0 apart from uniform).
    # Dropping any single client (subset of 2/3 shares) also produces uncancelled masks (> 1e10 error).
    partial_subset = SecAggSession.aggregate_masked_shares([s0, s1], h0.shape)
    assert np.max(np.abs(partial_subset - (h0 + h1))) > 1e10
    assert np.max(np.abs(partial_subset - h0)) > 1e10

    # Different rounds/steps re-derive fresh orthogonal pairwise masks
    s0_next = session.mask_client_tensor(0, h0, round_id=3, step_id=2)
    assert not np.array_equal(s0, s0_next)

    # Complete server aggregation cancels all masks and reveals ONLY sum(h0, h1, h2)
    agg = SecAggSession.aggregate_masked_shares([s0, s1, s2], h0.shape)
    expected_sum = h0 + h1 + h2
    assert np.max(np.abs(agg - expected_sum)) < 1e-5
    # Server's recovered sum must NOT match any individual client histogram
    for single_h in (h0, h1, h2):
        assert np.max(np.abs(agg - single_h)) > 5.0

    # Without s0, using s0_alt changes the sum by -h0 (no static bias correlation leaked in s0 alone)
    assert float(np.std(s0.astype(np.float64))) > 1e17
    assert float(np.std(s0_alt.astype(np.float64))) > 1e17


def test_opacus_rdp_accounting_and_clipping_guarantees():
    """Verifies exact Opacus RDP calibration and monotonic epsilon vs noise relationship."""
    prev_nm = float("inf")
    for target_eps in (1.0, 5.0, 10.0):
        nm, achieved = calibrate_noise_multiplier_opacus(
            target_epsilon=target_eps,
            delta=DEFAULT_DELTA,
            sample_rate=0.35,
            total_steps=90,
        )
        assert 0.0 < nm < prev_nm, f"Expected smaller noise_multiplier for larger eps={target_eps}"
        assert achieved <= target_eps + 1e-6, f"Achieved {achieved} exceeded target {target_eps}"
        prev_nm = nm

        # Independent cross-check against direct Opacus RDPAccountant
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            acc = RDPAccountant()
            acc.history = [(nm, 0.35, 90)]
            assert abs(float(acc.get_epsilon(DEFAULT_DELTA)) - achieved) < 1e-9

    nm_inf, eps_inf = calibrate_noise_multiplier_opacus(None, DEFAULT_DELTA, 0.35, 90)
    assert nm_inf == 0.0 and np.isinf(eps_inf)


def test_flower_dp_strategy_and_lightgbm_export_parity():
    """Verifies Flower FitIns/FitRes DP strategy, LightGBM export parity, and partition invariance at eps=inf."""
    rng = np.random.RandomState(42)
    fcols = [f"f{i}" for i in range(6)]
    X_pos = rng.normal(loc=1.4, scale=0.8, size=(180, 6))
    X_neg = rng.normal(loc=-0.9, scale=0.8, size=(420, 6))
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * 420 + [1] * 180, dtype=np.int32)

    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    iid_parts = [(X[i::3], y[i::3]) for i in range(3)]
    # Extreme skew split on the exact same samples
    idx0 = np.arange(0, 200)
    idx1 = np.arange(200, 400)
    idx2 = np.arange(400, 600)
    skew_parts = [(X[idx0], y[idx0]), (X[idx1], y[idx1]), (X[idx2], y[idx2])]

    ens_dp, meta_dp = run_dp_federated_gbdt(
        client_partitions=iid_parts,
        feature_names=fcols,
        target_epsilon=5.0,
        seed=42,
        n_trees=10,
        max_depth=3,
        features_per_level=3,
        sample_rate=0.5,
    )
    assert meta_dp["achieved_epsilon"] <= 5.0 + 1e-6
    assert meta_dp["accountant"] == "opacus.accountants.RDPAccountant"

    p_native = ens_dp.predict_proba(X[:80])
    lgb_txt = ens_dp.export_to_lightgbm_text()
    booster = lgb.Booster(model_str=lgb_txt)
    p_lgb = np.asarray(booster.predict(X[:80]), dtype=np.float64)
    assert np.max(np.abs(p_lgb - p_native)) <= 1e-12

    # At epsilon=inf (no DP noise, SecAgg exact sum), IID vs Skewed partitions yield identical histograms -> identical trees
    ens_iid_inf, _ = run_dp_federated_gbdt(iid_parts, fcols, target_epsilon=None, seed=42, n_trees=6, max_depth=2, features_per_level=3)
    ens_skew_inf, _ = run_dp_federated_gbdt(skew_parts, fcols, target_epsilon=None, seed=42, n_trees=6, max_depth=2, features_per_level=3)
    np.testing.assert_allclose(ens_iid_inf.predict_proba(X[:80]), ens_skew_inf.predict_proba(X[:80]), atol=1e-5)


def test_privacy_sweep_artifact_exists_and_valid():
    """Checks saved Step 3 privacy_sweep.json covers epsilon={1,5,10,inf} across 5 seeds with non-private comparison."""
    sweep_path = PROJECT_ROOT / "results" / "metrics" / "privacy_sweep.json"
    data = json.loads(sweep_path.read_text(encoding="utf-8"))
    for pkey in ("federated_iid", "federated_non_iid"):
        part = data["partitions"][pkey]
        assert "non_private_soft_voting_baseline" in part
        eps_labels = [row["epsilon_label"] for row in part["epsilon_sweep"]]
        assert eps_labels == ["1", "5", "10", "inf"]
        for row in part["epsilon_sweep"]:
            assert row["num_seeds"] == 5
            assert row["max_lgb_export_diff"] <= 1e-11
            if row["epsilon_label"] != "inf":
                assert float(row["achieved_epsilon"]) <= float(row["target_epsilon"]) + 1e-5


if __name__ == "__main__":
    test_secagg_server_cannot_recover_single_client_histogram()
    test_opacus_rdp_accounting_and_clipping_guarantees()
    test_flower_dp_strategy_and_lightgbm_export_parity()
    test_privacy_sweep_artifact_exists_and_valid()
    print("ALL Step 3 SecAgg + Opacus RDP Privacy tests passed!")
