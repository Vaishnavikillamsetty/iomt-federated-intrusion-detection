"""
PURPOSE: Saves the 3,264 WUSTL test rows in dataset/processed/wustl_raw_test.csv.
WHY:     The replay page must show records that the model has never seen in training.
HOW:     It makes the same 80/20 split as the training (random_state=42) and keeps the 20%.
         The values are copied without any change.

RUN:     python data_processing/make_raw_test_split.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_CSV = PROJECT_ROOT / "dataset" / "raw" / "WUSTL_EHMS_2020" / "wustl-ehms-2020_with_attacks_categories.csv"
OUT_CSV = PROJECT_ROOT / "dataset" / "processed" / "wustl_raw_test.csv"


def raw_test_rows() -> pd.DataFrame:
    """PURPOSE: The raw rows that belong to the test part."""
    from data.loaders import load_dataset

    raw = pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False)
    bundle = load_dataset("wustl_ehms", project_root=PROJECT_ROOT)
    if len(raw) != bundle.num_samples or not (raw["Label"].astype(int).to_numpy() == bundle.binary_labels).all():
        raise RuntimeError("Raw CSV rows do not line up with the loaded dataset.")
    _, test_idx = train_test_split(
        np.arange(len(raw)), test_size=0.20, stratify=bundle.multiclass_labels, random_state=42
    )
    return raw.iloc[test_idx]


if __name__ == "__main__":
    rows = raw_test_rows()
    rows.to_csv(OUT_CSV, index=False, lineterminator="\n")
    print(f"wrote {len(rows)} rows ({(rows['Label'].astype(int) == 1).sum()} attacks) to {OUT_CSV}")
