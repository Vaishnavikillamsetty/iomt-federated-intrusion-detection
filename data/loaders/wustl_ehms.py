"""
PURPOSE: Loads WUSTL-EHMS-2020, our main dataset.
         16,318 records: 23 network features and 8 body values of the patient.
         Classes: Normal, Spoofing (Man-in-the-Middle) and Data Alteration.

VIVA: Why is this your main dataset?
      It has network values AND patient values (heart rate, SpO2, temperature) together,
      so it fits medical devices best.
"""

from pathlib import Path
from typing import Dict, List, Optional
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
    PURPOSE: Gives records of the same attack burst the same group number (Block_ID).
    HOW:     A new group starts when the attack type changes, or after 100 normal records.
    WHY:     Records of one burst look almost the same. In the normal 80/20 split some of them
             are in training and some in the test, so the test is easier than real life.
             With whole bursts kept apart, the Attack F1 of the normal LightGBM model dropped
             from 88.84% to 19.51% in one test. A fairer test with five different parts is in
             federated_learning/grouped_evaluation.py. We report both kinds to be honest.

    VIVA: Why can the score be lower with groups?
          The model must find attack bursts that it has never seen before.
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
    """
    PURPOSE: Reads and cleans WUSTL. OUTPUT: a DatasetBundle with 31 features.
    HOW:     read CSV -> clean -> choose the 31 features -> make the labels -> make the groups
    """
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

    # Always the same 31 features in the same order. The models depend on the order.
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
