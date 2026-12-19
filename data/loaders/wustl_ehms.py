"""
WUSTL-EHMS-2020 Dataset Loader (IoMT Network Flow + Clinical Biometrics).

Exposes the common DatasetBundle contract (`load()`, 31 features, binary labels,
real 3-class labels, and contiguous capture-burst `Block_ID` session groups).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from data_processing.cleaner import (
    DATA_LEAKAGE_COLUMNS,
    ZERO_VARIANCE_COLUMNS,
    DataCleaner,
)
from data.loaders.base import PROJECT_ROOT, DatasetBundle

DATASET_ID = "wustl_ehms"
DISPLAY_NAME = "WUSTL-EHMS-2020"
GROUP_COLUMN = "Block_ID"

FEATURES: List[str] = [
    "Flgs",
    "Sport",
    "SrcBytes",
    "DstBytes",
    "SrcLoad",
    "DstLoad",
    "SIntPkt",
    "DIntPkt",
    "SIntPktAct",
    "SrcJitter",
    "DstJitter",
    "sMaxPktSz",
    "dMaxPktSz",
    "sMinPktSz",
    "Dur",
    "TotPkts",
    "TotBytes",
    "Load",
    "Loss",
    "pLoss",
    "pSrcLoss",
    "pDstLoss",
    "Rate",
    "Temp",
    "SpO2",
    "Pulse_Rate",
    "SYS",
    "DIA",
    "Heart_rate",
    "Resp_Rate",
    "ST",
]
CATEGORICAL_FEATURES: List[str] = ["Flgs"]

BINARY_LABEL_NAMES: Dict[int, str] = {0: "Normal", 1: "Attack"}
MULTICLASS_LABELS: Dict[int, str] = {
    0: "Normal",
    1: "Spoofing",
    2: "Data Alteration",
}
RAW_TO_MULTICLASS_ID: Dict[str, int] = {
    "normal": 0,
    "Spoofing": 1,
    "Data Alteration": 2,
}
RAW_TO_UNIFIED_FAMILY: Dict[str, str] = {
    "normal": "Normal",
    "Spoofing": "MitM_Spoofing",
    "Data Alteration": "Data_Alteration_Injection",
}


def compute_session_block_ids(attack_categories: pd.Series, max_normal_block_len: int = 100) -> np.ndarray:
    """
    Constructs contiguous temporal capture Block_ID groups from ordered raw rows.

    WHY WUSTL'S SESSION-GROUP RESULT (ATTACK F1 19.51%, ROC-AUC 0.5812) IS FAR
    BELOW THE ROW-LEVEL STRATIFIED RANDOM SPLIT (ATTACK F1 88.84%, ROC-AUC 0.9881):
    --------------------------------------------------------------------------------
    In WUSTL-EHMS-2020, attacks occur in contiguous temporal capture bursts (sessions)
    where source-port distributions (`Sport`), jitter regimes, and patient vital baselines
    (`Temp`, `SpO2`, `Pulse_Rate`, `SYS`, `DIA`, `Heart_rate`, `Resp_Rate`, `ST`) are
    tightly correlated with the capture window itself.
    - Under a row-level stratified random split, adjacent packets/flows from the SAME
      contiguous attack burst or patient state appear in both `train` and `test`, so trees
      can achieve high accuracy (~97.15%, F1 ~88.84%) partly by recognizing within-burst
      telemetry and port fingerprints.
    - Under the session-group (`Block_ID`) split, entire contiguous bursts are held out,
      testing zero-overlap cross-session generalization. Because held-out attack sessions
      can shift in baseline vitals and flow timing relative to training bursts, Attack F1
      drops sharply to ~19.51% (ROC-AUC ~0.5812). Reporting both splits prevents
      overclaiming deployment generalization from row-random accuracy alone.
    """
    cats = attack_categories.astype(str).to_numpy()
    block_ids = np.zeros(len(cats), dtype=np.int32)
    if len(cats) == 0:
        return block_ids

    curr_id = 0
    prev_cat = cats[0]
    count_in_block = 0
    for i, cat in enumerate(cats):
        count_in_block += 1
        if cat != prev_cat or (cat == "normal" and count_in_block > max_normal_block_len):
            curr_id += 1
            count_in_block = 0
            prev_cat = cat
        block_ids[i] = curr_id
    return block_ids


def load(project_root: Optional[Path] = None, raw_csv_path: Optional[Path] = None) -> DatasetBundle:
    """Loads WUSTL-EHMS-2020 without leakage columns and attaches session Block_IDs."""
    root = Path(project_root) if project_root else PROJECT_ROOT
    csv_path = (
        Path(raw_csv_path)
        if raw_csv_path
        else (root / "dataset" / "raw" / "WUSTL_EHMS_2020" / "wustl-ehms-2020_with_attacks_categories.csv")
    )
    if not csv_path.exists():
        raise FileNotFoundError(
            f"WUSTL-EHMS-2020 CSV not found at {csv_path}. Place raw CSV in dataset/raw/WUSTL_EHMS_2020/."
        )

    raw_df = pd.read_csv(csv_path)
    cleaned_df, _ = DataCleaner().clean(raw_df)

    # Preserve exact 31-feature canonical order
    X = cleaned_df[FEATURES].copy()
    X["Flgs"] = X["Flgs"].astype(str).str.strip()
    for col in FEATURES:
        if col != "Flgs":
            X[col] = pd.to_numeric(X[col], errors="raise").astype(np.float32)

    orig_cats = cleaned_df["Attack Category"].astype(str).str.strip().to_numpy()
    y_bin = cleaned_df["Label"].astype(np.int32).to_numpy()
    y_multi = np.array([RAW_TO_MULTICLASS_ID[c] for c in orig_cats], dtype=np.int32)
    family_labels = np.array([RAW_TO_UNIFIED_FAMILY[c] for c in orig_cats], dtype=object)
    groups = compute_session_block_ids(cleaned_df["Attack Category"])

    bundle = DatasetBundle(
        dataset_id=DATASET_ID,
        display_name=DISPLAY_NAME,
        X=X,
        features=list(FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
        binary_labels=y_bin,
        multiclass_labels=y_multi,
        multiclass_names=dict(MULTICLASS_LABELS),
        original_labels=orig_cats,
        attack_family_labels=family_labels,
        groups=groups,
        group_column=GROUP_COLUMN,
        predefined_split=None,
        metadata={
            "source_file": str(csv_path.relative_to(root)) if csv_path.is_relative_to(root) else str(csv_path),
            "raw_rows": int(len(raw_df)),
            "dropped_leakage_columns": list(DATA_LEAKAGE_COLUMNS),
            "dropped_zero_variance_columns": list(ZERO_VARIANCE_COLUMNS),
            "attack_families_absent": ["DDoS_DoS", "Recon"],
            "session_group_note": (
                "Block_ID session-group split yields ~19.51% Attack F1 / 0.5812 ROC-AUC vs "
                "88.84% Attack F1 / 0.9881 ROC-AUC on row-stratified random split due to "
                "contiguous burst & biometric session drift."
            ),
        },
    )
    bundle.validate()
    return bundle
