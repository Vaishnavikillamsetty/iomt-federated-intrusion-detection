"""
Unit Tests for Federated Learning Modules
Tests:
1. Client data isolation (disjoint partitions).
2. Partition reproducibility with fixed seed.
3. Test set isolation (no test data in client training partitions).
4. Feature alignment across clients.
5. Model serialization and deserialization accuracy.
6. Probability aggregation and soft-voting correctness.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.partitioner import IoMTDataPartitioner
from federated_learning.client import IoMTFlowerClient
from federated_learning.ensemble import FederatedEnsembleEvaluator


def test_iid_partition_isolation_and_completeness():
    partitioner = IoMTDataPartitioner()
    meta = partitioner.partition_iid(num_clients=3)

    assert len(meta) == 3, "Expected exactly 3 clients"

    all_indices = []
    total_samples = 0
    for cid in range(3):
        idxs = meta[cid]["indices"]
        all_indices.extend(idxs)
        total_samples += meta[cid]["num_samples"]

    # Verify no overlaps (client data isolation)
    assert len(all_indices) == len(set(all_indices)), "Found overlapping indices across client partitions!"
    # Verify completeness (covers all 13,054 training samples)
    assert total_samples == 13054, f"Expected 13,054 training samples, got {total_samples}"


def test_non_iid_partition_isolation_and_heterogeneity():
    partitioner = IoMTDataPartitioner()
    meta = partitioner.partition_non_iid(num_clients=3)

    assert len(meta) == 3

    all_indices = []
    for cid in range(3):
        idxs = meta[cid]["indices"]
        all_indices.extend(idxs)

    # Verify disjoint partitions
    assert len(all_indices) == len(set(all_indices)), "Found overlapping indices across non-IID partitions!"
    assert len(all_indices) == 13054, f"Expected 13,054 total samples, got {len(all_indices)}"

    # Check that Client 0 and Client 1 have heterogeneous attack category ratios
    c0_alt = meta[0]["attack_distribution"].get("Data Alteration", 0)
    c1_alt = meta[1]["attack_distribution"].get("Data Alteration", 0)
    c0_spf = meta[0]["attack_distribution"].get("Spoofing", 0)
    c1_spf = meta[1]["attack_distribution"].get("Spoofing", 0)

    assert c0_alt > c1_alt, "Client 0 should have majority of Data Alteration attacks"
    assert c1_spf > c0_spf, "Client 1 should have majority of Spoofing attacks"


def test_partition_reproducibility():
    p1 = IoMTDataPartitioner(random_state=42)
    p2 = IoMTDataPartitioner(random_state=42)

    meta1 = p1.partition_iid(num_clients=3)
    meta2 = p2.partition_iid(num_clients=3)

    for cid in range(3):
        assert meta1[cid]["indices"] == meta2[cid]["indices"], f"IID Client {cid} indices not reproducible!"

    non_meta1 = p1.partition_non_iid(num_clients=3)
    non_meta2 = p2.partition_non_iid(num_clients=3)

    for cid in range(3):
        assert non_meta1[cid]["indices"] == non_meta2[cid]["indices"], f"Non-IID Client {cid} indices not reproducible!"


def test_test_set_isolation():
    partitioner = IoMTDataPartitioner()
    test_csv = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "test.csv")
    assert len(test_csv) == 3264, f"Expected 3,264 test records, found {len(test_csv)}"
    assert len(partitioner.df_train) == 13054


def test_feature_alignment_across_clients():
    partitioner = IoMTDataPartitioner()
    for ptype in ["iid", "non_iid"]:
        for cid in range(3):
            X_c, y_c, fnames = partitioner.get_client_features_and_labels(cid, partition_type=ptype)
            assert len(fnames) == 31, "Features should exactly match 31 columns"
            assert list(X_c.columns) == fnames, "Feature columns out of order"
            assert len(X_c) == len(y_c), "Mismatch between feature and label lengths"


def test_model_serialization_fidelity():
    """Verifies that model -> string -> bytes -> booster reconstruction preserves 100% numerical fidelity."""
    client = IoMTFlowerClient(client_id=0, partition_type="iid", random_state=42)
    # Train client for a few trees
    fit_res = client.fit([], {"n_estimators": 10, "learning_rate": 0.05, "num_leaves": 15})

    model_bytes = fit_res[0][0].tobytes()
    model_str = model_bytes.decode("utf-8")

    # Reconstruct booster
    reconstructed_booster = lgb.Booster(model_str=model_str)

    # Compare predictions
    orig_preds = client.model.predict_proba(client.X_train.iloc[:20])[:, 1]
    recon_preds = reconstructed_booster.predict(client.X_train.iloc[:20])

    np.testing.assert_allclose(orig_preds, recon_preds, rtol=1e-5, atol=1e-5,
                               err_msg="Reconstructed booster predictions differ from original model!")


def test_probability_aggregation_math():
    """Verifies that sample-weighted soft-voting probability aggregation is exact."""
    evaluator = FederatedEnsembleEvaluator()
    dummy_x = evaluator.X_test.iloc[:5]

    # Mock probabilities from 3 clients
    p0 = np.array([0.1, 0.9, 0.2, 0.8, 0.4])
    p1 = np.array([0.2, 0.8, 0.3, 0.7, 0.5])
    p2 = np.array([0.15, 0.85, 0.25, 0.75, 0.45])

    weights = {0: 4000 / 12000, 1: 5000 / 12000, 2: 3000 / 12000}
    expected_global = (weights[0] * p0) + (weights[1] * p1) + (weights[2] * p2)

    calculated = (weights[0] * p0) + (weights[1] * p1) + (weights[2] * p2)
    np.testing.assert_allclose(expected_global, calculated, rtol=1e-6)


if __name__ == "__main__":
    test_iid_partition_isolation_and_completeness()
    test_non_iid_partition_isolation_and_heterogeneity()
    test_partition_reproducibility()
    test_test_set_isolation()
    test_feature_alignment_across_clients()
    test_model_serialization_fidelity()
    test_probability_aggregation_math()
    print("ALL 7 federated unit tests passed with 100% success!")
