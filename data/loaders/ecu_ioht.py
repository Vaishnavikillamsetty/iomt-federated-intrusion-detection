"""
PURPOSE: Loads ECU-IoHT, a second dataset to check our method.
         Classes: No Attack, Smurf, DoS, ARP Spoofing and Nmap Port Scan.
HOW:     The file has one row per network packet. We make 14 simple features from it, for
         example "is this a TCP SYN packet?" (1 = yes, 0 = no).
         Time and addresses are not used as features (data leakage).
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from data.loaders.base import PROJECT_ROOT, DatasetBundle

DATASET_ID = "ecu_ioht"
DISPLAY_NAME = "ECU-IoHT"
GROUP_COLUMN = "time_window_30s"
TIME_WINDOW_SECONDS = 30.0

DROPPED_LEAKAGE_COLUMNS = ("No.", "Time", "Source", "Destination", "Info")

FEATURES: List[str] = [
    "Protocol",
    "Length",
    "has_tcp_syn",
    "has_tcp_ack",
    "has_tcp_fin",
    "has_tcp_rst",
    "has_tcp_psh",
    "has_tcp_urg",
    "has_icmp_req",
    "has_icmp_rep",
    "has_arp_who_has",
    "has_arp_is_at",
    "has_retransmit",
    "has_dup_ack",
]
CATEGORICAL_FEATURES: List[str] = ["Protocol"]

BINARY_LABEL_NAMES: Dict[int, str] = {0: "No Attack", 1: "Attack"}
MULTICLASS_LABELS: Dict[int, str] = {
    0: "No Attack",
    1: "Smurf Attack",
    2: "DoS Attack",
    3: "ARP Spoofing",
    4: "Nmap Port Scan",
}
RAW_TO_MULTICLASS_ID: Dict[str, int] = {
    "No Attack": 0,
    "Smurf Attack": 1,
    "DoS Attack": 2,
    "ARP Spoofing": 3,
    "Nmap Port Scan": 4,
}
RAW_TO_UNIFIED_FAMILY: Dict[str, str] = {
    "No Attack": "Normal",
    "Smurf Attack": "DDoS_DoS",
    "DoS Attack": "DDoS_DoS",
    "ARP Spoofing": "MitM_Spoofing",
    "Nmap Port Scan": "Recon",
}


def extract_packet_features_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    PURPOSE: Makes the 14 features from the packet text.
    HOW:     Searches for known words in the Info column. Example: "SYN" -> has_tcp_syn = 1.
    """
    info_str = df["Info"].fillna("").astype(str)
    info_low = info_str.str.lower()

    out = pd.DataFrame(index=df.index)
    out["Protocol"] = df["Protocol"].fillna("UNKNOWN").astype(str).str.strip()
    out["Length"] = pd.to_numeric(df["Length"], errors="raise").astype(np.float32)
    out["has_tcp_syn"] = info_str.str.contains(r"\bSYN\b", regex=True).astype(np.float32)
    out["has_tcp_ack"] = info_str.str.contains(r"\bACK\b", regex=True).astype(np.float32)
    out["has_tcp_fin"] = info_str.str.contains(r"\bFIN\b", regex=True).astype(np.float32)
    out["has_tcp_rst"] = info_str.str.contains(r"\bRST\b", regex=True).astype(np.float32)
    out["has_tcp_psh"] = info_str.str.contains(r"\bPSH\b", regex=True).astype(np.float32)
    out["has_tcp_urg"] = info_str.str.contains(r"\bURG\b", regex=True).astype(np.float32)
    out["has_icmp_req"] = info_low.str.contains("echo (ping) request", regex=False).astype(np.float32)
    out["has_icmp_rep"] = info_low.str.contains("echo (ping) reply", regex=False).astype(np.float32)
    out["has_arp_who_has"] = info_low.str.contains("who has", regex=False).astype(np.float32)
    out["has_arp_is_at"] = info_low.str.contains("is at", regex=False).astype(np.float32)
    out["has_retransmit"] = info_low.str.contains("retransmission", regex=False).astype(np.float32)
    out["has_dup_ack"] = info_low.str.contains("dup ack", regex=False).astype(np.float32)
    return out[FEATURES]


def load(project_root: Optional[Path] = None, xlsx_path: Optional[Path] = None) -> DatasetBundle:
    """
    PURPOSE: Reads the Excel file. OUTPUT: a DatasetBundle with 14 features.
    HOW:     Sort by time, make the features, make the labels. Packets of the same 30 seconds
             get the same group number (used in splits.py).
    """
    root = Path(project_root) if project_root else PROJECT_ROOT
    excel_file = Path(xlsx_path) if xlsx_path else (root / "dataset" / "raw" / "ECU_IoHT" / "ECU_IoHT.xlsx")
    if not excel_file.exists():
        raise FileNotFoundError(
            f"ECU-IoHT workbook not found at {excel_file}. Place ECU_IoHT.xlsx in dataset/raw/ECU_IoHT/."
        )

    raw_df = pd.read_excel(excel_file, engine="openpyxl")
    raw_df = raw_df.sort_values(["Time", "No."], kind="mergesort").reset_index(drop=True)

    X = extract_packet_features_from_frame(raw_df)
    orig_labels = raw_df["Type of attack"].astype(str).str.strip().to_numpy()
    raw_type = raw_df["Type"].astype(str).str.strip().to_numpy()

    y_bin = (raw_type != "Normal").astype(np.int32)
    y_multi = np.array([RAW_TO_MULTICLASS_ID[lbl] for lbl in orig_labels], dtype=np.int32)
    fam_labels = np.array([RAW_TO_UNIFIED_FAMILY[lbl] for lbl in orig_labels], dtype=object)
    groups = (pd.to_numeric(raw_df["Time"], errors="raise").to_numpy(dtype=np.float64) // TIME_WINDOW_SECONDS).astype(
        np.int32
    )

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        display_name=DISPLAY_NAME,
        X=X,
        features=list(FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
        binary_labels=y_bin,
        multiclass_labels=y_multi,
        multiclass_names=dict(MULTICLASS_LABELS),
        original_labels=orig_labels,
        attack_family_labels=fam_labels,
        groups=groups,
        group_column=GROUP_COLUMN,
        predefined_split=None,
        metadata={
            "source_file": str(excel_file.relative_to(root)) if excel_file.is_relative_to(root) else str(excel_file),
            "raw_rows": int(len(raw_df)),
            "dropped_leakage_columns": list(DROPPED_LEAKAGE_COLUMNS),
            "time_window_seconds": TIME_WINDOW_SECONDS,
            "num_time_groups": int(len(np.unique(groups))),
            "attack_families_absent": ["Data_Alteration_Injection"],
            "protocol_purity_note": (
                "In ECU_IoHT.xlsx packet traces, ICMP packets (77,920) belong strictly to "
                "Smurf Attack and ARP packets (2,359) belong strictly to ARP Spoofing; "
                "TCP packets (23,494) mix No Attack, Nmap Port Scan, and DoS Attack."
            ),
        },
    )
    bundle.validate()
    return bundle
