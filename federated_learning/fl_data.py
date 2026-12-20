"""
Dataset preparation for the federated LightGBM pipeline.

Builds (and caches) the train/test arrays and the per-client partitions for each
dataset named in the abstract:
- wustl_ehms  : WUSTL-EHMS-2020 (primary evaluation)
- ecu_ioht    : ECU-IoHT (cross-domain validation)
- ciciomt2024 : CICIoMT2024 WiFi + MQTT (cross-domain validation)

The split logic is reused from `federated_learning/multi_dataset.py` so every number
stays comparable with the earlier centralized baselines. Features are NOT standardized:
the federated pipeline bins raw values on a fixed, data-independent grid, so no
statistic computed from client data is needed before training.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "results" / "cache"
DATASETS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")
DISPLAY_NAMES = {
    "wustl_ehms": "WUSTL-EHMS-2020",
    "ecu_ioht": "ECU-IoHT",
    "ciciomt2024": "CICIoMT2024 (WiFi + MQTT)",
}


@dataclass
class PreparedDataset:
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
    """Loads a dataset through its loader, applies the canonical split and caches arrays."""
    path = cache_path(dataset_id)
    if path.exists() and not refresh:
        return load_prepared(path)
    prepared, artifacts = build_dataset(dataset_id, random_state)
    save_prepared(prepared, path)
    save_preprocessor(dataset_id, artifacts, prepared)
    return prepared


def save_preprocessor(dataset_id: str, artifacts: Dict, prepared: PreparedDataset) -> None:
    """Stores the categorical encoder the API needs to turn raw records into model input.
    No scaler: the federated LightGBM models read raw feature values."""
    import joblib

    out = preprocessor_path(dataset_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "dataset_id": dataset_id,
            "display_name": DISPLAY_NAMES[dataset_id],
            "features": list(artifacts["features"]),
            "categorical_features": list(artifacts["categorical_features"]),
            "categorical_encoder": artifacts["categorical_encoder"],
            "scaler": None,
            "binary_label_names": {0: "Normal", 1: "Attack"},
            "multiclass_names": dict(prepared.class_names),
        },
        out,
    )


def build_dataset(dataset_id: str, random_state: int = 42):
    from data.loaders import fit_transform_split, load_dataset
    from federated_learning.multi_dataset import _prepare_dataset_split

    bundle = load_dataset(dataset_id, project_root=PROJECT_ROOT)
    import pandas as pd

    if dataset_id == "ciciomt2024":
        tr_idx, te_idx = _ciciomt_split(bundle, random_state)
        X_train_df = bundle.X.iloc[tr_idx].reset_index(drop=True)
        X_te_raw = bundle.X.iloc[te_idx].reset_index(drop=True)
        y_train_bin, y_train_multi = bundle.binary_labels[tr_idx], bundle.multiclass_labels[tr_idx]
        y_te_bin, y_te_multi = bundle.binary_labels[te_idx], bundle.multiclass_labels[te_idx]
    else:
        (
            X_tr_raw,
            X_val_raw,
            X_te_raw,
            y_tr_bin,
            y_val_bin,
            y_te_bin,
            y_tr_multi,
            y_val_multi,
            y_te_multi,
            _orig_tr,
            _protocol,
            _group_info,
        ) = _prepare_dataset_split(bundle, dataset_id, random_state=random_state)
        # Federated clients do not need a separate validation split: merge it back into training.
        X_train_df = pd.concat([X_tr_raw, X_val_raw], ignore_index=True)
        y_train_bin = np.concatenate([y_tr_bin, y_val_bin])
        y_train_multi = np.concatenate([y_tr_multi, y_val_multi])

    X_tr, [X_te], artifacts = fit_transform_split(
        X_train_df, [X_te_raw], bundle.features, bundle.categorical_features, scale_numeric=False
    )
    te_mask = _test_mask(bundle, dataset_id, len(X_te_raw), random_state)
    test_orig = np.asarray(bundle.original_labels)[te_mask] if te_mask is not None else np.array([])

    prepared = PreparedDataset(
        dataset_id=dataset_id,
        features=list(bundle.features),
        class_names={int(k): str(v) for k, v in bundle.multiclass_names.items()},
        X_train=X_tr.to_numpy(dtype=np.float32),
        y_train_bin=np.asarray(y_train_bin, dtype=np.int32),
        y_train_multi=np.asarray(y_train_multi, dtype=np.int32),
        X_test=X_te.to_numpy(dtype=np.float32),
        y_test_bin=np.asarray(y_te_bin, dtype=np.int32),
        y_test_multi=np.asarray(y_te_multi, dtype=np.int32),
        test_original_labels=test_orig.astype(str),
    )
    return prepared, artifacts


FLOOD_CAP_PER_CAPTURE = 15000


def _ciciomt_split(bundle, random_state: int):
    """
    Official capture-disjoint CICIoMT2024 split (train/*.csv vs test/*.csv).

    Only the ~45 very large DDoS/DoS flood captures are capped at 15,000 rows each to keep
    federated training fast. Every non-flood capture (Benign, ARP spoofing / MitM, Recon,
    MQTT malformed data) is kept in full. The earlier pipeline capped Benign too
    (192,732 -> 15,000 rows), which made the model flag normal traffic as MitM.
    All official test rows are kept.
    """
    tr_all = np.flatnonzero(bundle.predefined_split == "train")
    te_idx = np.flatnonzero(bundle.predefined_split == "test")
    rng = np.random.RandomState(random_state)
    groups = np.asarray(bundle.groups)[tr_all]
    families = np.asarray(bundle.attack_family_labels)[tr_all]
    keep: List[np.ndarray] = []
    for g in np.unique(groups):
        pos = np.flatnonzero(groups == g)
        is_flood = str(families[pos[0]]) == "DDoS_DoS"
        if is_flood and len(pos) > FLOOD_CAP_PER_CAPTURE:
            pos = np.sort(rng.choice(pos, size=FLOOD_CAP_PER_CAPTURE, replace=False))
        keep.append(tr_all[pos])
    return np.sort(np.concatenate(keep)), te_idx


def _test_mask(bundle, dataset_id: str, n_test: int, random_state: int):
    """Recovers the original per-row attack labels of the test split (for per-attack reports)."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    idx = np.arange(bundle.num_samples, dtype=np.int64)
    if dataset_id == "wustl_ehms":
        _, te = train_test_split(idx, test_size=0.20, stratify=bundle.multiclass_labels, random_state=random_state)
    elif dataset_id == "ecu_ioht":
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
        _, te = next(gss.split(idx, bundle.multiclass_labels, groups=bundle.groups))
    else:
        te = np.where(bundle.predefined_split == "test")[0]
    return te if len(te) == n_test else None


def save_prepared(p: PreparedDataset, path: Path) -> None:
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


def make_partitions(
    p: PreparedDataset, partition: str, num_clients: int = 3, alpha: float = 0.5, random_state: int = 42
) -> List[np.ndarray]:
    """IID (stratified) or Dirichlet(alpha) non-IID index partitions of the training set."""
    from federated_learning.multi_dataset import partition_dirichlet_non_iid, partition_iid_stratified

    if partition == "iid":
        return partition_iid_stratified(p.y_train_multi, num_clients=num_clients, random_state=random_state)
    if partition == "non_iid":
        return partition_dirichlet_non_iid(
            p.y_train_multi, p.y_train_bin, num_clients=num_clients, alpha=alpha, random_state=random_state
        )
    raise ValueError(f"Unknown partition: {partition}")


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
