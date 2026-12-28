"""
PURPOSE: Loads CICIoMT2024 (WiFi and MQTT traffic), a third dataset to check our method.
         45 network features. Classes: Benign, DDoS/DoS, Recon, MitM and Data Injection.
HOW:     The dataset has many CSV files. The file name tells the attack type, and the folder
         tells if the file is for training or for testing.
         Bluetooth files are not in our copy. If they are added later, they are loaded too.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from data.loaders.base import PROJECT_ROOT, DatasetBundle

DATASET_ID = "ciciomt2024"
DISPLAY_NAME = "CICIoMT2024"
GROUP_COLUMN = "capture_group"

FEATURES: List[str] = [
    "Header_Length",
    "Protocol Type",
    "Duration",
    "Rate",
    "Srate",
    "Drate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IGMP",
    "IPv",
    "LLC",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Number",
    "Magnitue",
    "Radius",
    "Covariance",
    "Variance",
    "Weight",
]
CATEGORICAL_FEATURES: List[str] = []

BINARY_LABEL_NAMES: Dict[int, str] = {0: "Benign", 1: "Attack"}
MULTICLASS_LABELS: Dict[int, str] = {
    0: "Benign",
    1: "DDoS_DoS",
    2: "Recon",
    3: "MitM_Spoofing",
    4: "Data_Alteration_Injection",
}
FAMILY_NAME_TO_ID: Dict[str, int] = {
    "Normal": 0,
    "DDoS_DoS": 1,
    "Recon": 2,
    "MitM_Spoofing": 3,
    "Data_Alteration_Injection": 4,
}


def parse_ciciomt_filename(filename: str) -> Tuple[str, str, int, str]:
    """
    Maps a CICIoMT2024 CSV filename to (original_attack_name, unified_family, multiclass_id, protocol_subset).
    No labels exist inside CICIoMT2024 CSV columns; labels come directly from official capture filenames.
    """
    stem = Path(filename).name
    for suffix in ("_train.pcap.csv", "_test.pcap.csv", ".pcap.csv", "_train.csv", "_test.csv", ".csv"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break

    low = stem.lower()
    if low.startswith("mqtt-"):
        protocol_subset = "MQTT"
    elif "bluetooth" in low or low.startswith("ble"):
        protocol_subset = "Bluetooth"
    else:
        protocol_subset = "WiFi"

    # Canonical fine-grained label (merges numbered capture shards e.g. ICMP1..ICMP8)
    orig_label = stem.rstrip("0123456789") if any(
        tag in stem for tag in ("ICMP", "SYN", "TCP", "UDP")
    ) else stem

    if low.startswith("benign"):
        family = "Normal"
    elif "arp_spoofing" in low or "spoof" in low:
        family = "MitM_Spoofing"
    elif "malformed_data" in low or "injection" in low or "alter" in low:
        family = "Data_Alteration_Injection"
    elif low.startswith("recon"):
        family = "Recon"
    elif "ddos" in low or "dos" in low:
        family = "DDoS_DoS"
    else:
        raise ValueError(f"Unrecognized CICIoMT2024 attack class filename: {filename}")

    return orig_label, family, FAMILY_NAME_TO_ID[family], protocol_subset


def _discover_csv_entries(dataset_dir: Path) -> Tuple[List[Dict[str, Any]], bool]:
    """Discovers WiFi+MQTT CSVs and automatically picks up Bluetooth/ CSVs if present."""
    entries: List[Dict[str, Any]] = []

    wifi_mqtt_dir = dataset_dir / "wifi and mqtt" / "attacks" / "csv"
    for split_name in ("train", "test"):
        split_dir = wifi_mqtt_dir / split_name
        if split_dir.exists():
            for csv_file in sorted(split_dir.glob("*.csv")):
                entries.append(
                    {
                        "path": csv_file,
                        "split": split_name,
                        "source_root": "wifi and mqtt",
                    }
                )

    bluetooth_present = False
    seen_bt_files = set()
    for bt_name in ("bluetooth", "Bluetooth"):
        bt_dir = dataset_dir / bt_name
        if bt_dir.exists() and bt_dir.is_dir():
            bt_files = sorted(bt_dir.rglob("*.csv"))
            if bt_files:
                bluetooth_present = True
                for csv_file in bt_files:
                    resolved_bt = csv_file.resolve()
                    if resolved_bt in seen_bt_files:
                        continue
                    seen_bt_files.add(resolved_bt)
                    rel_parts = [p.lower() for p in csv_file.relative_to(bt_dir).parent.parts]
                    split_name = "test" if "test" in rel_parts else "train"
                    entries.append(
                        {
                            "path": csv_file,
                            "split": split_name,
                            "source_root": bt_name,
                            "force_protocol": "Bluetooth",
                        }
                    )

    if not entries:
        raise FileNotFoundError(
            f"No CICIoMT2024 CSV files found under {dataset_dir}. "
            "Expected wifi and mqtt/attacks/csv/{train,test}/*.csv."
        )
    return entries, bluetooth_present


def load(
    project_root: Optional[Path] = None,
    dataset_dir: Optional[Path] = None,
    split: str = "all",
    max_rows_per_file: Optional[int] = None,
    random_state: int = 42,
) -> DatasetBundle:
    """
    Loads CICIoMT2024 flow CSVs cleanly.

    Args:
        split: 'all', 'train', or 'test'.
        max_rows_per_file: Optional deterministic per-capture row cap for balanced training;
            when None, loads all rows from matching CSVs.
    """
    if split not in {"all", "train", "test"}:
        raise ValueError(f"split must be 'all', 'train', or 'test', got {split!r}")

    root = Path(project_root) if project_root else PROJECT_ROOT
    base_dir = Path(dataset_dir) if dataset_dir else (root / "dataset" / "raw" / "CICIoMT2024")
    entries, bluetooth_present = _discover_csv_entries(base_dir)
    if split != "all":
        entries = [e for e in entries if e["split"] == split]

    rng = np.random.RandomState(random_state)
    dtype_map = {col: np.float32 for col in FEATURES}

    df_chunks: List[pd.DataFrame] = []
    bin_chunks: List[np.ndarray] = []
    multi_chunks: List[np.ndarray] = []
    orig_chunks: List[np.ndarray] = []
    fam_chunks: List[np.ndarray] = []
    grp_chunks: List[np.ndarray] = []
    split_chunks: List[np.ndarray] = []
    proto_counts: Dict[str, int] = {}
    file_counts: Dict[str, int] = {}

    for entry in entries:
        csv_path: Path = entry["path"]
        orig_label, family, multi_id, proto_subset = parse_ciciomt_filename(csv_path.name)
        if entry.get("force_protocol"):
            proto_subset = entry["force_protocol"]

        df_part = pd.read_csv(csv_path, usecols=FEATURES, dtype=dtype_map)
        raw_n = len(df_part)
        if max_rows_per_file is not None and raw_n > max_rows_per_file:
            keep_idx = np.sort(rng.choice(raw_n, size=max_rows_per_file, replace=False))
            df_part = df_part.iloc[keep_idx].reset_index(drop=True)

        n = len(df_part)
        if n == 0:
            continue

        df_chunks.append(df_part)
        bin_chunks.append(np.full(n, 0 if multi_id == 0 else 1, dtype=np.int32))
        multi_chunks.append(np.full(n, multi_id, dtype=np.int32))
        orig_chunks.append(np.full(n, orig_label, dtype=object))
        fam_chunks.append(np.full(n, family, dtype=object))
        grp_chunks.append(np.full(n, f"{entry['split']}::{csv_path.stem}", dtype=object))
        split_chunks.append(np.full(n, entry["split"], dtype=object))

        proto_counts[proto_subset] = proto_counts.get(proto_subset, 0) + n
        file_counts[f"{entry['split']}/{csv_path.name}"] = n

    X = pd.concat(df_chunks, ignore_index=True)
    y_bin = np.concatenate(bin_chunks)
    y_multi = np.concatenate(multi_chunks)
    orig_arr = np.concatenate(orig_chunks)
    fam_arr = np.concatenate(fam_chunks)
    grp_arr = np.concatenate(grp_chunks)
    split_arr = np.concatenate(split_chunks)

    present_protocols = sorted(proto_counts.keys())
    absent_subsets = [] if bluetooth_present else ["Bluetooth"]

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        display_name="CICIoMT2024 (" + " + ".join(present_protocols) + ")",
        X=X,
        features=list(FEATURES),
        categorical_features=[],
        binary_labels=y_bin,
        multiclass_labels=y_multi,
        multiclass_names=dict(MULTICLASS_LABELS),
        original_labels=orig_arr,
        attack_family_labels=fam_arr,
        groups=grp_arr,
        group_column=GROUP_COLUMN,
        predefined_split=split_arr,
        metadata={
            "dataset_dir": str(base_dir.relative_to(root)) if base_dir.is_relative_to(root) else str(base_dir),
            "bluetooth_present": bluetooth_present,
            "present_protocol_subsets": present_protocols,
            "absent_subsets": absent_subsets,
            "protocol_row_counts": proto_counts,
            "num_source_csv_files": len(entries),
            "max_rows_per_file": max_rows_per_file,
            "note": (
                "Official capture-disjoint train/test CSV split preserved. "
                + (
                    "Bluetooth CSV subset automatically discovered and included."
                    if bluetooth_present
                    else "Bluetooth subset absent on disk (dataset/raw/CICIoMT2024/bluetooth/); "
                    "WiFi + MQTT subsets loaded."
                )
            ),
        },
    )
    bundle.validate()
    return bundle
