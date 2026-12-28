"""
PURPOSE: Saves test rows of all three datasets in dataset/processed/ for the replay page.
WHY:     The replay page must show records that the models have never seen in training.
HOW:     It makes the same split as the training (random_state=42) and keeps only test rows.
         The values are copied without any change.

OUTPUT:  wustl_raw_test.csv        all 3,264 test rows
         ecu_ioht_raw_test.csv     all 19,458 test rows, in mixed order
         ciciomt2024_raw_test.csv  5,000 of the 1,614,182 test rows (see ciciomt_test_rows)

RUN:     python data_processing/make_raw_test_split.py

VIVA: Why are only 5,000 CICIoMT2024 rows used in the replay?
      The full test part has 1.6 million rows and 96% of them are flood attacks. A smaller
      mix shows every attack type. The scores on the results page still use all test rows.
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
OUT_FOLDER = PROJECT_ROOT / "dataset" / "processed"

CICIOMT_REPLAY_ROWS = 5000
CICIOMT_ROWS_PER_ATTACK = 200


def raw_test_rows() -> pd.DataFrame:
    """PURPOSE: The raw WUSTL rows that belong to the test part."""
    from data.loaders import load_dataset

    raw = pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False)
    bundle = load_dataset("wustl_ehms", project_root=PROJECT_ROOT)
    if len(raw) != bundle.num_samples or not (raw["Label"].astype(int).to_numpy() == bundle.binary_labels).all():
        raise RuntimeError("Raw CSV rows do not line up with the loaded dataset.")
    _, test_idx = train_test_split(
        np.arange(len(raw)), test_size=0.20, stratify=bundle.multiclass_labels, random_state=42
    )
    return raw.iloc[test_idx]


def _table_with_labels(bundle, rows: np.ndarray) -> pd.DataFrame:
    """PURPOSE: The features of the chosen rows, plus the real answer (for the score only)."""
    table = bundle.X.iloc[rows].reset_index(drop=True)
    table["Label"] = np.asarray(bundle.binary_labels)[rows]
    table["Attack_Category"] = np.asarray(bundle.original_labels)[rows]
    return table


def ecu_test_rows() -> pd.DataFrame:
    """PURPOSE: All ECU-IoHT test rows. They are mixed, because the attacks were recorded one after another."""
    from data.loaders import load_dataset
    from federated_learning.splits import split_train_test

    bundle = load_dataset("ecu_ioht", project_root=PROJECT_ROOT)
    _, test = split_train_test(bundle, "ecu_ioht")
    return _table_with_labels(bundle, np.random.RandomState(42).permutation(test))


def ciciomt_test_rows() -> pd.DataFrame:
    """
    PURPOSE: A mix of CICIoMT2024 test rows.
    HOW:     200 random rows of every attack type. The rest, up to 5,000, are normal rows.
    """
    from data.loaders import load_dataset
    from federated_learning.splits import split_train_test

    bundle = load_dataset("ciciomt2024", project_root=PROJECT_ROOT)
    _, test = split_train_test(bundle, "ciciomt2024")
    random = np.random.RandomState(42)
    attack_names = np.asarray(bundle.original_labels)[test].astype(str)
    is_attack = np.asarray(bundle.binary_labels)[test] == 1

    chosen = []
    for name in np.unique(attack_names[is_attack]):
        rows = test[is_attack & (attack_names == name)]
        chosen.append(random.choice(rows, size=min(CICIOMT_ROWS_PER_ATTACK, len(rows)), replace=False))
    normal_needed = CICIOMT_REPLAY_ROWS - sum(len(rows) for rows in chosen)
    chosen.append(random.choice(test[~is_attack], size=normal_needed, replace=False))
    return _table_with_labels(bundle, random.permutation(np.concatenate(chosen)))


if __name__ == "__main__":
    for file_name, make_rows in (
        ("wustl_raw_test.csv", raw_test_rows),
        ("ecu_ioht_raw_test.csv", ecu_test_rows),
        ("ciciomt2024_raw_test.csv", ciciomt_test_rows),
    ):
        rows = make_rows()
        rows.to_csv(OUT_FOLDER / file_name, index=False, lineterminator="\n")
        print(f"wrote {len(rows)} rows ({(rows['Label'].astype(int) == 1).sum()} attacks) to {file_name}")
