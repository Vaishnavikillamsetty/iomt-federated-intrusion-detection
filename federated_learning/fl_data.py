"""
PURPOSE: Prepares the data for federated training: read, split, change text to numbers, save.
WHY:     Reading the raw files is slow, so the result is saved in results/cache/ and used again.
HOW:     raw files -> data/loaders -> splits.py (train and test) -> encode text -> NumPy arrays

The three datasets of the abstract:
    wustl_ehms   WUSTL-EHMS-2020 (main dataset)
    ecu_ioht     ECU-IoHT (extra check)
    ciciomt2024  CICIoMT2024, WiFi and MQTT (extra check)

VIVA: Do you scale the features?
      Not for the federated model. Trees only ask "is the value above the border?", so the
      size of the numbers does not matter. Also, no statistics of client data are needed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.splits import (  # noqa: E402
    partition_dirichlet_non_iid,
    partition_iid_stratified,
    split_train_test,
)

CACHE_DIR = PROJECT_ROOT / "results" / "cache"
DATASETS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")
DISPLAY_NAMES = {
    "wustl_ehms": "WUSTL-EHMS-2020",
    "ecu_ioht": "ECU-IoHT",
    "ciciomt2024": "CICIoMT2024 (WiFi + MQTT)",
}


@dataclass
class PreparedDataset:
    """
    PURPOSE: One dataset, ready for training.
             X = features, y_..._bin = Normal/Attack, y_..._multi = attack type number.
    """

    dataset_id: str
    features: List[str]
    class_names: Dict[int, str]
    X_train: np.ndarray
    y_train_bin: np.ndarray
    y_train_multi: np.ndarray
    X_test: np.ndarray
    y_test_bin: np.ndarray
    y_test_multi: np.ndarray
    test_original_labels: np.ndarray

    @property
    def display_name(self) -> str:
        return DISPLAY_NAMES[self.dataset_id]

    def labels(self, task: str, split: str) -> np.ndarray:
        """INPUT: task is "binary" or "multiclass", split is "train" or "test"."""
        if task == "binary":
            return self.y_train_bin if split == "train" else self.y_test_bin
        return self.y_train_multi if split == "train" else self.y_test_multi

    def num_classes(self, task: str) -> int:
        return 2 if task == "binary" else len(self.class_names)

    def task_class_names(self, task: str) -> Dict[int, str]:
        return {0: "Normal", 1: "Attack"} if task == "binary" else dict(self.class_names)


def cache_path(dataset_id: str) -> Path:
    return CACHE_DIR / f"{dataset_id}.npz"


def preprocessor_path(dataset_id: str) -> Path:
    return PROJECT_ROOT / "models" / "fedlgbm" / dataset_id / "preprocessor.joblib"


def prepare_dataset(dataset_id: str, random_state: int = 42, refresh: bool = False) -> PreparedDataset:
    """
    PURPOSE: Gives a dataset that is ready for training. This is the function others call.
    HOW:     Uses the saved copy if there is one. Otherwise builds the dataset and saves it.
             refresh=True builds it again.
    """
    path = cache_path(dataset_id)
    if path.exists() and not refresh:
        return load_prepared(path)
    prepared, artifacts = build_dataset(dataset_id, random_state)
    save_prepared(prepared, path)
    save_preprocessor(dataset_id, artifacts, prepared)
    return prepared


def build_dataset(dataset_id: str, random_state: int = 42) -> Tuple[PreparedDataset, Dict]:
    """
    PURPOSE: Builds the training and test arrays from the raw files.
    OUTPUT:  The prepared dataset, and the encoder that changes text columns to numbers.
    """
    from data.loaders import fit_transform_split, load_dataset

    bundle = load_dataset(dataset_id, project_root=PROJECT_ROOT)
    train_rows, test_rows = split_train_test(bundle, dataset_id, random_state)

    # The encoder learns from the training rows only, so nothing leaks in from the test rows.
    X_train, [X_test], artifacts = fit_transform_split(
        bundle.X.iloc[train_rows].reset_index(drop=True),
        [bundle.X.iloc[test_rows].reset_index(drop=True)],
        bundle.features,
        bundle.categorical_features,
        scale_numeric=False,
    )

    prepared = PreparedDataset(
        dataset_id=dataset_id,
        features=list(bundle.features),
        class_names={int(number): str(name) for number, name in bundle.multiclass_names.items()},
        X_train=X_train.to_numpy(dtype=np.float32),
        y_train_bin=np.asarray(bundle.binary_labels[train_rows], dtype=np.int32),
        y_train_multi=np.asarray(bundle.multiclass_labels[train_rows], dtype=np.int32),
        X_test=X_test.to_numpy(dtype=np.float32),
        y_test_bin=np.asarray(bundle.binary_labels[test_rows], dtype=np.int32),
        y_test_multi=np.asarray(bundle.multiclass_labels[test_rows], dtype=np.int32),
        test_original_labels=np.asarray(bundle.original_labels)[test_rows].astype(str),
    )
    return prepared, artifacts


def make_partitions(
    data: PreparedDataset, partition: str, num_clients: int = 3, alpha: float = 0.5, random_state: int = 42
) -> List[np.ndarray]:
    """
    PURPOSE: Divides the training records between the gateways.
    INPUT:   partition is "iid" (same mix everywhere) or "non_iid" (different mix per gateway)
    OUTPUT:  One list of row numbers per gateway.
    """
    if partition == "iid":
        return partition_iid_stratified(data.y_train_multi, num_clients=num_clients, random_state=random_state)
    if partition == "non_iid":
        return partition_dirichlet_non_iid(
            data.y_train_multi, data.y_train_bin, num_clients=num_clients, alpha=alpha, random_state=random_state
        )
    raise ValueError(f"Unknown partition: {partition}")


def save_preprocessor(dataset_id: str, artifacts: Dict, prepared: PreparedDataset) -> None:
    """
    PURPOSE: Saves the encoder and the feature list, so the backend can prepare new records
             in the same way as the training records.
    """
    import joblib

    path = preprocessor_path(dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "dataset_id": dataset_id,
            "display_name": DISPLAY_NAMES[dataset_id],
            "features": list(artifacts["features"]),
            "categorical_features": list(artifacts["categorical_features"]),
            "categorical_encoder": artifacts["categorical_encoder"],
            "scaler": None,  # the federated models read the raw values
            "binary_label_names": {0: "Normal", 1: "Attack"},
            "multiclass_names": dict(prepared.class_names),
        },
        path,
    )


def save_prepared(p: PreparedDataset, path: Path) -> None:
    """PURPOSE: Saves the prepared arrays in one file, so the next run starts quickly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        X_train=p.X_train,
        y_train_bin=p.y_train_bin,
        y_train_multi=p.y_train_multi,
        X_test=p.X_test,
        y_test_bin=p.y_test_bin,
        y_test_multi=p.y_test_multi,
        test_original_labels=p.test_original_labels,
        meta=np.frombuffer(
            json.dumps(
                {"dataset_id": p.dataset_id, "features": p.features, "class_names": p.class_names}
            ).encode("utf-8"),
            dtype=np.uint8,
        ),
    )


def load_prepared(path: Path) -> PreparedDataset:
    """PURPOSE: Reads the file written by save_prepared."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].tobytes().decode("utf-8"))
        return PreparedDataset(
            dataset_id=meta["dataset_id"],
            features=list(meta["features"]),
            class_names={int(k): v for k, v in meta["class_names"].items()},
            X_train=z["X_train"],
            y_train_bin=z["y_train_bin"],
            y_train_multi=z["y_train_multi"],
            X_test=z["X_test"],
            y_test_bin=z["y_test_bin"],
            y_test_multi=z["y_test_multi"],
            test_original_labels=z["test_original_labels"],
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prepare and cache federated datasets.")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--preprocessor-only", action="store_true", help="only (re)write the API preprocessor")
    args = ap.parse_args()
    for ds in args.datasets:
        if args.preprocessor_only:
            prep, arts = build_dataset(ds)
            save_preprocessor(ds, arts, prep)
            print(f"{ds}: wrote {preprocessor_path(ds)}")
            continue
        prep = prepare_dataset(ds, refresh=args.refresh)
        print(
            f"{ds}: train={prep.X_train.shape} test={prep.X_test.shape} "
            f"classes={prep.class_names} test_attacks={sorted(set(prep.test_original_labels.tolist()))[:12]}"
        )
