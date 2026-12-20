"""
Pytest verification suite for Step 2 Multi-Dataset Loaders:
- WUSTL-EHMS-2020
- ECU-IoHT
- CICIoMT2024 (WiFi + MQTT present, Bluetooth auto-discovery hook verified)

Verifies:
1. Exact feature shapes and zero leakage columns (no IPs, MACs, packet numbers, timestamps, raw Info).
2. Binary vs multi-class label alignment (class 0 strictly Normal, >= 1 Attack).
3. Group-aware splitting preserves zero group overlap between train and test.
4. CICIoMT2024 loader auto-detects bluetooth/ CSVs if added later without code changes.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from data.loaders import ciciomt2024, ecu_ioht, wustl_ehms


def test_wustl_ehms_loader_shapes_and_no_leakage():
    bundle = wustl_ehms.load()
    bundle.validate()

    assert bundle.dataset_id == "wustl_ehms"
    assert bundle.num_samples == 16318
    assert bundle.num_features == 31
    assert bundle.num_classes == 3
    assert bundle.group_column == "Block_ID"
    assert bundle.groups is not None

    forbidden = {"SrcAddr", "DstAddr", "SrcMac", "DstMac", "Packet_num", "Label", "Attack Category"}
    assert forbidden.isdisjoint(set(bundle.features))

    # Verify GroupShuffleSplit has zero group overlap
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(bundle.X, bundle.binary_labels, groups=bundle.groups))
    assert set(bundle.groups[tr_idx]).isdisjoint(set(bundle.groups[te_idx]))


def test_ecu_ioht_loader_shapes_and_no_leakage():
    bundle = ecu_ioht.load()
    bundle.validate()

    assert bundle.dataset_id == "ecu_ioht"
    assert bundle.num_samples == 111207
    assert bundle.num_features == 14
    assert bundle.num_classes == 5
    assert bundle.group_column == "time_window_30s"
    assert bundle.groups is not None

    # No raw IP/timestamp/row-number/info-length leakage
    forbidden = {"No.", "Time", "Source", "Destination", "Info", "info_len", "Type", "Type of attack"}
    assert forbidden.isdisjoint(set(bundle.features))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(bundle.X, bundle.binary_labels, groups=bundle.groups))
    assert set(bundle.groups[tr_idx]).isdisjoint(set(bundle.groups[te_idx]))


def test_ciciomt2024_loader_bounded_sample_and_bluetooth_autodiscovery(tmp_path: Path):
    # Fast bounded load from real CICIoMT2024 WiFi+MQTT CSVs (<=5 rows per CSV)
    bundle = ciciomt2024.load(max_rows_per_file=5)
    bundle.validate()

    assert bundle.dataset_id == "ciciomt2024"
    assert bundle.num_features == 45
    assert bundle.predefined_split is not None
    assert set(np.unique(bundle.predefined_split).tolist()) == {"train", "test"}
    assert bundle.metadata["bluetooth_present"] is False
    assert "Label" not in bundle.features

    # Synthetic tmp_path verification that bluetooth/ CSVs are automatically picked up
    bt_train = tmp_path / "bluetooth" / "train"
    bt_test = tmp_path / "bluetooth" / "test"
    bt_train.mkdir(parents=True)
    bt_test.mkdir(parents=True)

    cols = list(ciciomt2024.FEATURES)
    df_benign = pd.DataFrame(np.zeros((6, len(cols)), dtype=np.float32), columns=cols)
    df_attack = pd.DataFrame(np.ones((6, len(cols)), dtype=np.float32), columns=cols)
    df_benign.to_csv(bt_train / "Benign_train.pcap.csv", index=False)
    df_attack.to_csv(bt_train / "DDoS-TCP_Flood_train.pcap.csv", index=False)
    df_benign.to_csv(bt_test / "Benign_test.pcap.csv", index=False)
    df_attack.to_csv(bt_test / "DDoS-TCP_Flood_test.pcap.csv", index=False)

    bt_bundle = ciciomt2024.load(dataset_dir=tmp_path, max_rows_per_file=10)
    bt_bundle.validate()
    assert bt_bundle.metadata["bluetooth_present"] is True
    assert bt_bundle.num_samples == 24
    assert bt_bundle.num_features == 45
