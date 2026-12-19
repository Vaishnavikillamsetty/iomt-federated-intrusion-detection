"""
Multi-Dataset Centralized & Flower Federated Evaluation Pipeline (Step 2).

Runs reproducible Centralized Baseline, Federated IID, and Federated Non-IID
(Dirichlet alpha=0.5 partition across 3 simulated Flower clients) across:
- wustl_ehms  (WUSTL-EHMS-2020: 31 features, binary + 3-class, row-split + Block_ID session-group ablation)
- ecu_ioht    (ECU-IoHT: 15 clean header/syntax features, binary + 5-class, 30s time-window GroupShuffleSplit)
- ciciomt2024 (CICIoMT2024 WiFi+MQTT; Bluetooth auto-detected if added later: 45 features, binary + 5-class, official capture-disjoint train/test CSV split)

Never touches Phase 3-5 artifacts in models/baseline, models/federated, or results/metrics/{baseline,federated}_evaluation.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import flwr as fl
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from flwr.common import FitRes, ndarrays_to_parameters, parameters_to_ndarrays
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.loaders import DatasetBundle, fit_transform_split, load_dataset
from federated_learning.server import MockClientProxy
from federated_learning.strategy import FedSoftVotingStrategy

DEFAULT_DATASETS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")
DEFAULT_NUM_CLIENTS = 3
DEFAULT_DIRICHLET_ALPHA = 0.5
DEFAULT_RANDOM_STATE = 42


def partition_iid_stratified(y: np.ndarray, num_clients: int = 3, random_state: int = 42) -> List[np.ndarray]:
    """Uniformly distributes sample indices across clients while stratifying class ratios."""
    rng = np.random.RandomState(random_state)
    buckets: List[List[int]] = [[] for _ in range(num_clients)]
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        splits = np.array_split(cls_idx, num_clients)
        for cid, part in enumerate(splits):
            buckets[cid].extend(part.tolist())

    out: List[np.ndarray] = []
    for cid in range(num_clients):
        arr = np.asarray(buckets[cid], dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out


def partition_dirichlet_non_iid(
    y_multi: np.ndarray,
    y_bin: np.ndarray,
    num_clients: int = 3,
    alpha: float = DEFAULT_DIRICHLET_ALPHA,
    random_state: int = 42,
    min_samples_per_client: int = 50,
) -> List[np.ndarray]:
    """
    Partitions training indices across `num_clients` using per-class symmetric
    Dirichlet(alpha) draws on multi-class labels. Guarantees every client receives
    at least `min_samples_per_client` samples and both binary classes (0 and 1).
    """
    unique_classes = np.unique(y_multi)
    for attempt in range(25):
        rng = np.random.RandomState(random_state + attempt * 17)
        client_lists: List[List[int]] = [[] for _ in range(num_clients)]
        for cls in unique_classes:
            cls_idx = np.where(y_multi == cls)[0]
            rng.shuffle(cls_idx)
            probs = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            counts = rng.multinomial(len(cls_idx), probs)
            cursor = 0
            for cid in range(num_clients):
                c = int(counts[cid])
                if c > 0:
                    client_lists[cid].extend(cls_idx[cursor : cursor + c].tolist())
                    cursor += c

        valid = all(
            len(lst) >= min_samples_per_client and len(np.unique(y_bin[np.asarray(lst, dtype=np.int64)])) >= 2
            for lst in client_lists
        )
        if valid:
            out: List[np.ndarray] = []
            for lst in client_lists:
                arr = np.asarray(lst, dtype=np.int64)
                rng.shuffle(arr)
                out.append(arr)
            return out

    raise RuntimeError(f"Failed to draw balanced Dirichlet(alpha={alpha}) partition across {num_clients} clients.")


class MultiDatasetFlowerClient(fl.client.NumPyClient):
    """Flower NumPyClient training local binary or multiclass LightGBM Booster."""

    def __init__(
        self,
        client_id: int,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        feature_names: List[str],
        task: str,
        num_classes: int,
        random_state: int = 42,
    ):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.feature_names = list(feature_names)
        self.task = task
        self.num_classes = num_classes
        self.random_state = random_state
        self.num_samples = int(len(X_train))

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        n_estimators = int(config.get("n_estimators", 150))
        learning_rate = float(config.get("learning_rate", 0.05))
        num_leaves = int(config.get("num_leaves", 31))

        weights = compute_sample_weight("balanced", self.y_train).astype(np.float32)
        ds = lgb.Dataset(
            self.X_train.to_numpy(dtype=np.float32),
            label=self.y_train,
            weight=weights,
            feature_name=self.feature_names,
            free_raw_data=True,
        )
        params: Dict[str, Any] = {
            "objective": "binary" if self.task == "binary" else "multiclass",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "seed": self.random_state + self.client_id,
            "verbose": -1,
            "n_jobs": -1,
        }
        if self.task == "multiclass":
            params["num_class"] = int(self.num_classes)

        t0 = time.perf_counter()
        booster = lgb.train(params, ds, num_boost_round=n_estimators)
        fit_sec = time.perf_counter() - t0

        model_bytes = np.frombuffer(booster.model_to_string().encode("utf-8"), dtype=np.uint8)
        metrics = {
            "client_id": self.client_id,
            "train_samples": self.num_samples,
            "training_time_sec": float(fit_sec),
            "model_size_bytes": int(len(model_bytes)),
        }
        return [model_bytes], self.num_samples, metrics


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pred_elapsed_sec: float,
) -> Dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(np.int32)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "fpr": fpr,
        "fnr": fnr,
        "latency_ms_per_sample": float((pred_elapsed_sec / max(1, len(y_true))) * 1000.0),
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
    }


def _compute_multiclass_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Dict[int, str],
    pred_elapsed_sec: float,
) -> Dict[str, Any]:
    y_pred = np.argmax(y_prob, axis=1).astype(np.int32)
    label_ids = sorted(class_names.keys())
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    per_class_f1_arr = f1_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    per_class_rec_arr = recall_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    per_class_prec_arr = precision_score(y_true, y_pred, labels=label_ids, average=None, zero_division=0)
    per_class = {}
    for idx, cid in enumerate(label_ids):
        cname = class_names[cid]
        per_class[cname] = {
            "precision": float(per_class_prec_arr[idx]),
            "recall": float(per_class_rec_arr[idx]),
            "f1_score": float(per_class_f1_arr[idx]),
            "support": int(np.sum(y_true == cid)),
        }

    roc_ovr: Optional[float]
    try:
        present = np.unique(y_true)
        if len(present) == len(label_ids) and len(label_ids) > 2:
            roc_ovr = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        else:
            roc_ovr = None
    except ValueError:
        roc_ovr = None

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr_macro": roc_ovr,
        "latency_ms_per_sample": float((pred_elapsed_sec / max(1, len(y_true))) * 1000.0),
        "class_names": [class_names[cid] for cid in label_ids],
        "per_class_metrics": per_class,
        "confusion_matrix": {
            "labels": [class_names[cid] for cid in label_ids],
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        },
    }


def _train_centralized_booster(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    features: List[str],
    task: str,
    num_classes: int,
    n_estimators: int,
    random_state: int,
) -> Tuple[lgb.Booster, float, int]:
    tr_weights = compute_sample_weight("balanced", y_tr).astype(np.float32)
    dtrain = lgb.Dataset(
        X_tr.to_numpy(dtype=np.float32),
        label=y_tr,
        weight=tr_weights,
        feature_name=features,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        X_val.to_numpy(dtype=np.float32),
        label=y_val,
        feature_name=features,
        reference=dtrain,
        free_raw_data=True,
    )
    params: Dict[str, Any] = {
        "objective": "binary" if task == "binary" else "multiclass",
        "metric": "binary_logloss" if task == "binary" else "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "seed": random_state,
        "verbose": -1,
        "n_jobs": -1,
    }
    if task == "multiclass":
        params["num_class"] = int(num_classes)

    t0 = time.perf_counter()
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False), lgb.log_evaluation(period=0)],
    )
    fit_sec = time.perf_counter() - t0
    best_iter = int(booster.best_iteration) if booster.best_iteration > 0 else n_estimators
    return booster, fit_sec, best_iter


def _run_federated_soft_voting(
    X_tr_full: pd.DataFrame,
    y_tr_full: np.ndarray,
    client_indices: List[np.ndarray],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    features: List[str],
    class_names: Dict[int, str],
    multiclass_orig: np.ndarray,
    task: str,
    partition_type: str,
    save_dir: Path,
    n_estimators: int = 150,
    random_state: int = 42,
) -> Dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    strategy = FedSoftVotingStrategy(
        partition_type=partition_type,
        models_dir=save_dir,
        min_fit_clients=len(client_indices),
        min_available_clients=len(client_indices),
    )

    clients = [
        MultiDatasetFlowerClient(
            client_id=cid,
            X_train=X_tr_full.iloc[idxs].reset_index(drop=True),
            y_train=y_tr_full[idxs],
            feature_names=features,
            task=task,
            num_classes=len(class_names),
            random_state=random_state,
        )
        for cid, idxs in enumerate(client_indices)
    ]

    dummy_params = ndarrays_to_parameters([])
    config = {"n_estimators": n_estimators, "learning_rate": 0.05, "num_leaves": 31}
    client_results = []
    client_distributions: Dict[str, Any] = {}
    total_train_sec = 0.0

    for cid, client in enumerate(clients):
        fit_ndarrays, n_examples, metrics = client.fit(dummy_params.tensors, config)
        total_train_sec += float(metrics["training_time_sec"])
        res = FitRes(
            status=fl.common.Status(fl.common.Code.OK, "Success"),
            parameters=ndarrays_to_parameters(fit_ndarrays),
            num_examples=n_examples,
            metrics=metrics,
        )
        client_results.append((MockClientProxy(cid=str(cid)), res))

        idxs = client_indices[cid]
        cats, cnts = np.unique(multiclass_orig[idxs], return_counts=True)
        client_distributions[str(cid)] = {
            "num_samples": int(len(idxs)),
            "class_counts": {str(c): int(n) for c, n in zip(cats, cnts)},
        }

    strategy.aggregate_fit(server_round=1, results=client_results, failures=[])

    # Evaluate global weighted soft-voting ensemble and individual clients
    X_test_np = X_test.to_numpy(dtype=np.float32)
    t_pred0 = time.perf_counter()
    if task == "binary":
        ens_prob = np.zeros(len(X_test), dtype=np.float64)
    else:
        ens_prob = np.zeros((len(X_test), len(class_names)), dtype=np.float64)

    per_client_eval: Dict[str, Any] = {}
    for cid in sorted(strategy.client_models.keys()):
        booster = strategy.client_models[cid]
        w = float(strategy.client_weights[cid])
        t_c0 = time.perf_counter()
        p_c = np.asarray(booster.predict(X_test_np), dtype=np.float64)
        c_elapsed = time.perf_counter() - t_c0
        ens_prob += w * p_c
        if task == "binary":
            c_met = _compute_binary_metrics(y_test, p_c, c_elapsed)
        else:
            c_met = _compute_multiclass_metrics(y_test, p_c, class_names, c_elapsed)
        per_client_eval[str(cid)] = c_met

    ens_elapsed = time.perf_counter() - t_pred0
    if task == "binary":
        ens_metrics = _compute_binary_metrics(y_test, ens_prob, ens_elapsed)
    else:
        ens_metrics = _compute_multiclass_metrics(y_test, ens_prob, class_names, ens_elapsed)

    meta = {
        "partition_type": partition_type,
        "task": task,
        "num_clients": len(clients),
        "client_weights": {str(k): float(v) for k, v in strategy.client_weights.items()},
        "client_sample_counts": {str(k): int(v) for k, v in strategy.client_sample_counts.items()},
        "decision_threshold": 0.5 if task == "binary" else None,
        "class_names": {str(k): v for k, v in class_names.items()},
        "communication_kb": float(round(strategy.communication_overhead_bytes / 1024.0, 2)),
    }
    with open(save_dir / "ensemble_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    ens_metrics["training_time_sec"] = float(total_train_sec)
    ens_metrics["communication_kb"] = meta["communication_kb"]
    ens_metrics["client_weights"] = meta["client_weights"]
    ens_metrics["client_distributions"] = client_distributions
    ens_metrics["per_client_metrics"] = per_client_eval
    return ens_metrics


def _prepare_dataset_split(
    bundle: DatasetBundle,
    dataset_id: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, Any],
    Optional[Dict[str, Any]],
]:
    """Creates zero-leakage dataset splits preserving exact scientific semantics."""
    n = bundle.num_samples
    indices = np.arange(n, dtype=np.int64)
    session_group_info: Optional[Dict[str, Any]] = None

    if dataset_id == "wustl_ehms":
        # Reproduce exact canonical Phase 2/3 stratified split (random_state=42)
        tr_full_idx, te_idx = train_test_split(
            indices, test_size=0.20, stratify=bundle.multiclass_labels, random_state=random_state
        )
        tr_idx, val_idx = train_test_split(
            tr_full_idx,
            test_size=0.20,
            stratify=bundle.binary_labels[tr_full_idx],
            random_state=random_state,
        )
        split_protocol = {
            "primary_split": "canonical_row_stratified_80_20",
            "train_samples": int(len(tr_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(te_idx)),
            "note": (
                "Matches Phase 2/3 WUSTL stratified split (10,443 train / 2,611 val / 3,264 test). "
                "Accompanied by an explicit Block_ID GroupShuffleSplit robustness check."
            ),
        }

        # Group-aware Block_ID split (same logic explaining ~19.5% Attack F1 drop)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
        g_tr_full, g_te = next(gss.split(indices, bundle.binary_labels, groups=bundle.groups))
        g_tr, g_val = train_test_split(
            g_tr_full,
            test_size=0.20,
            stratify=bundle.binary_labels[g_tr_full],
            random_state=random_state,
        )
        X_g_tr_raw = bundle.X.iloc[g_tr].reset_index(drop=True)
        X_g_tr_sc, [X_g_val_sc, X_g_te_sc], _ = fit_transform_split(
            X_g_tr_raw,
            [bundle.X.iloc[g_val].reset_index(drop=True), bundle.X.iloc[g_te].reset_index(drop=True)],
            bundle.features,
            bundle.categorical_features,
            scale_numeric=True,
        )
        grp_booster, grp_fit_sec, _ = _train_centralized_booster(
            X_g_tr_sc,
            bundle.binary_labels[g_tr],
            X_g_val_sc,
            bundle.binary_labels[g_val],
            bundle.features,
            "binary",
            2,
            300,
            random_state,
        )
        t_gp = time.perf_counter()
        grp_prob = np.asarray(grp_booster.predict(X_g_te_sc.to_numpy(dtype=np.float32)), dtype=np.float64)
        grp_elapsed = time.perf_counter() - t_gp
        session_group_info = _compute_binary_metrics(bundle.binary_labels[g_te], grp_prob, grp_elapsed)
        session_group_info["training_time_sec"] = float(grp_fit_sec)
        session_group_info["split_type"] = "Block_ID_GroupShuffleSplit_80_20"
        session_group_info["train_samples"] = int(len(g_tr))
        session_group_info["test_samples"] = int(len(g_te))
        session_group_info["why_lower_than_random_split"] = bundle.metadata.get("session_group_note")

    elif dataset_id == "ecu_ioht":
        # Strictly group-aware split over 30s chronological capture windows
        gss_te = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
        tr_full_idx, te_idx = next(gss_te.split(indices, bundle.multiclass_labels, groups=bundle.groups))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
        sub_tr_pos, sub_val_pos = next(
            gss_val.split(tr_full_idx, bundle.multiclass_labels[tr_full_idx], groups=bundle.groups[tr_full_idx])
        )
        tr_idx = tr_full_idx[sub_tr_pos]
        val_idx = tr_full_idx[sub_val_pos]
        split_protocol = {
            "primary_split": "time_window_30s_GroupShuffleSplit",
            "train_samples": int(len(tr_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(te_idx)),
            "train_groups": int(len(np.unique(bundle.groups[tr_full_idx]))),
            "test_groups": int(len(np.unique(bundle.groups[te_idx]))),
            "note": "Chronological 30s capture windows held out via GroupShuffleSplit to eliminate adjacent-packet leakage.",
        }

    elif dataset_id == "ciciomt2024":
        # Official capture-disjoint train/*.csv vs test/*.csv split
        tr_full_idx = np.where(bundle.predefined_split == "train")[0]
        te_idx = np.where(bundle.predefined_split == "test")[0]
        # Subsample only huge flood train CSVs deterministically for FL runtime while retaining 100% of test rows
        rng = np.random.RandomState(random_state)
        capped_tr_parts: List[np.ndarray] = []
        max_per_group = 15000
        grp_series = pd.Series(bundle.groups[tr_full_idx], index=tr_full_idx)
        for _, grp_idxs in grp_series.groupby(grp_series).groups.items():
            idx_arr = np.asarray(list(grp_idxs), dtype=np.int64)
            if len(idx_arr) > max_per_group:
                idx_arr = np.sort(rng.choice(idx_arr, size=max_per_group, replace=False))
            capped_tr_parts.append(idx_arr)
        tr_capped_idx = np.sort(np.concatenate(capped_tr_parts))
        tr_idx, val_idx = train_test_split(
            tr_capped_idx,
            test_size=0.15,
            stratify=bundle.multiclass_labels[tr_capped_idx],
            random_state=random_state,
        )
        split_protocol = {
            "primary_split": "official_capture_disjoint_train_test_csvs",
            "raw_train_rows": int(len(tr_full_idx)),
            "train_samples": int(len(tr_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(te_idx)),
            "train_sampling": (
                f"Deterministic capture-stratified cap <= {max_per_group:,} rows per train CSV "
                f"(retaining 100% of rare attack CSVs); evaluated on ALL {len(te_idx):,} official test rows."
            ),
            "bluetooth_present": bool(bundle.metadata.get("bluetooth_present", False)),
            "note": bundle.metadata.get("note"),
        }
    else:
        raise ValueError(f"Unsupported dataset_id: {dataset_id}")

    X_tr_raw = bundle.X.iloc[tr_idx].reset_index(drop=True)
    X_val_raw = bundle.X.iloc[val_idx].reset_index(drop=True)
    X_te_raw = bundle.X.iloc[te_idx].reset_index(drop=True)

    return (
        X_tr_raw,
        X_val_raw,
        X_te_raw,
        bundle.binary_labels[tr_idx],
        bundle.binary_labels[val_idx],
        bundle.binary_labels[te_idx],
        bundle.multiclass_labels[tr_idx],
        bundle.multiclass_labels[val_idx],
        bundle.multiclass_labels[te_idx],
        bundle.original_labels[tr_idx],
        split_protocol,
        session_group_info,
    )


def _extract_real_test_samples(
    X_te_raw: pd.DataFrame,
    y_te_bin: np.ndarray,
    orig_te_labels: Optional[np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Extracts 1 real benign and 1 real attack raw feature record from held-out test split."""
    out: Dict[str, Dict[str, Any]] = {}
    norm_pos = np.where(y_te_bin == 0)[0]
    atk_pos = np.where(y_te_bin == 1)[0]
    for key, arr in (("normal", norm_pos), ("attack", atk_pos)):
        if len(arr) > 0:
            row = X_te_raw.iloc[int(arr[0])].to_dict()
            clean_row: Dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, (np.floating, float)):
                    clean_row[k] = float(v)
                elif isinstance(v, (np.integer, int)):
                    clean_row[k] = int(v)
                else:
                    clean_row[k] = str(v)
            out[key] = clean_row
    return out


def run_dataset_pipeline(
    dataset_id: str,
    project_root: Path = PROJECT_ROOT,
    random_state: int = DEFAULT_RANDOM_STATE,
    num_clients: int = DEFAULT_NUM_CLIENTS,
    dirichlet_alpha: float = DEFAULT_DIRICHLET_ALPHA,
) -> Dict[str, Any]:
    """Runs complete binary & multiclass Centralized + FL IID + FL Non-IID Dirichlet evaluation."""
    print(f"\n{'=' * 70}\n[MultiDataset] Loading {dataset_id}...\n{'=' * 70}")
    bundle = load_dataset(dataset_id, project_root=project_root)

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
        orig_tr_labels,
        split_protocol,
        session_group_info,
    ) = _prepare_dataset_split(bundle, dataset_id, random_state=random_state)

    # Fit encoder & scaler strictly on training split (never on val/test)
    X_tr, [X_val, X_te], prep_artifacts = fit_transform_split(
        X_tr_raw,
        [X_val_raw, X_te_raw],
        bundle.features,
        bundle.categorical_features,
        scale_numeric=True,
    )

    models_base = project_root / "models" / "multi" / dataset_id
    models_base.mkdir(parents=True, exist_ok=True)
    prep_artifacts["dataset_id"] = dataset_id
    prep_artifacts["display_name"] = bundle.display_name
    prep_artifacts["binary_label_names"] = {0: "Normal", 1: "Attack"}
    prep_artifacts["multiclass_names"] = dict(bundle.multiclass_names)
    joblib.dump(prep_artifacts, models_base / "preprocessor.joblib")

    # Compute deterministic IID & Non-IID Dirichlet(alpha=0.5) partitions once on training set
    iid_indices = partition_iid_stratified(y_tr_multi, num_clients=num_clients, random_state=random_state)
    dirichlet_indices = partition_dirichlet_non_iid(
        y_tr_multi,
        y_tr_bin,
        num_clients=num_clients,
        alpha=dirichlet_alpha,
        random_state=random_state,
    )

    n_trees_cent = 300 if dataset_id == "wustl_ehms" else 200
    n_trees_fl = 150

    sample_records = _extract_real_test_samples(X_te_raw, y_te_bin, None)

    results_by_task: Dict[str, Any] = {}
    X_te_np = X_te.to_numpy(dtype=np.float32)

    for task in ("binary", "multiclass"):
        y_tr_t = y_tr_bin if task == "binary" else y_tr_multi
        y_val_t = y_val_bin if task == "binary" else y_val_multi
        y_te_t = y_te_bin if task == "binary" else y_te_multi
        class_names = {0: "Normal", 1: "Attack"} if task == "binary" else dict(bundle.multiclass_names)

        task_dir = models_base / task
        cent_dir = task_dir / "centralized_baseline"
        cent_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{dataset_id}][{task}] Training Centralized LightGBM...")
        cent_booster, cent_fit_sec, best_iter = _train_centralized_booster(
            X_tr,
            y_tr_t,
            X_val,
            y_val_t,
            bundle.features,
            task,
            len(class_names),
            n_trees_cent,
            random_state,
        )
        cent_booster.save_model(str(cent_dir / "model.txt"))

        t_p0 = time.perf_counter()
        cent_prob = np.asarray(cent_booster.predict(X_te_np), dtype=np.float64)
        cent_pred_sec = time.perf_counter() - t_p0
        if task == "binary":
            cent_metrics = _compute_binary_metrics(y_te_t, cent_prob, cent_pred_sec)
        else:
            cent_metrics = _compute_multiclass_metrics(y_te_t, cent_prob, class_names, cent_pred_sec)
        cent_metrics["training_time_sec"] = float(cent_fit_sec)
        cent_metrics["best_iteration"] = int(best_iter)
        cent_metrics["communication_kb"] = 0.0

        print(f"[{dataset_id}][{task}] Running Flower Federated IID ({num_clients} clients)...")
        iid_metrics = _run_federated_soft_voting(
            X_tr,
            y_tr_t,
            iid_indices,
            X_te,
            y_te_t,
            bundle.features,
            class_names,
            orig_tr_labels,
            task,
            "iid",
            task_dir / "federated_iid",
            n_estimators=n_trees_fl,
            random_state=random_state,
        )

        print(
            f"[{dataset_id}][{task}] Running Flower Federated Non-IID (Dirichlet alpha={dirichlet_alpha}, {num_clients} clients)..."
        )
        non_iid_metrics = _run_federated_soft_voting(
            X_tr,
            y_tr_t,
            dirichlet_indices,
            X_te,
            y_te_t,
            bundle.features,
            class_names,
            orig_tr_labels,
            task,
            f"non_iid_dirichlet_alpha_{dirichlet_alpha}",
            task_dir / "federated_non_iid",
            n_estimators=n_trees_fl,
            random_state=random_state,
        )

        comparison = {
            "Centralized_Baseline": cent_metrics,
            "Federated_IID_Ensemble": iid_metrics,
            "Federated_Non_IID_Ensemble": non_iid_metrics,
        }
        results_by_task[task] = {
            "comparison": comparison,
            "partition_strategy": {
                "iid": "stratified_uniform",
                "non_iid": f"dirichlet_alpha_{dirichlet_alpha}",
                "num_clients": num_clients,
                "alpha": dirichlet_alpha,
            },
        }
        if task == "binary" and session_group_info is not None:
            results_by_task[task]["session_group_ablation"] = session_group_info

    # Free-form class distribution summary
    orig_vals, orig_cnts = np.unique(bundle.original_labels, return_counts=True)
    fam_vals, fam_cnts = np.unique(bundle.attack_family_labels, return_counts=True)

    report = {
        "dataset_id": dataset_id,
        "display_name": bundle.display_name,
        "num_total_samples": bundle.num_samples,
        "num_features": bundle.num_features,
        "features": list(bundle.features),
        "categorical_features": list(bundle.categorical_features),
        "group_column": bundle.group_column,
        "split_protocol": split_protocol,
        "class_mapping": {
            "binary": {0: "Normal", 1: "Attack"},
            "multiclass": {str(k): v for k, v in bundle.multiclass_names.items()},
            "original_label_counts": {str(k): int(v) for k, v in zip(orig_vals, orig_cnts)},
            "unified_family_counts": {str(k): int(v) for k, v in zip(fam_vals, fam_cnts)},
        },
        "metadata": bundle.metadata,
        "binary": results_by_task["binary"],
        "multiclass": results_by_task["multiclass"],
        "sample_records": sample_records,
    }

    out_dir = project_root / "results" / "metrics" / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[MultiDataset] Saved evaluation report: {out_path}")
    return report


def run_all_datasets(
    dataset_ids: Tuple[str, ...] = DEFAULT_DATASETS,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Runs all registered multi-dataset pipelines and saves overview index."""
    reports: Dict[str, Any] = {}
    for did in dataset_ids:
        reports[did] = run_dataset_pipeline(did, project_root=project_root)

    out_dir = project_root / "results" / "metrics" / "datasets"
    all_reports: Dict[str, Any] = {}
    for did in DEFAULT_DATASETS:
        if did in reports:
            all_reports[did] = reports[did]
        elif (out_dir / f"{did}.json").exists():
            with open(out_dir / f"{did}.json", "r", encoding="utf-8") as f:
                all_reports[did] = json.load(f)

    index_payload = {
        "datasets": [
            {
                "dataset_id": did,
                "display_name": rep["display_name"],
                "num_total_samples": rep["num_total_samples"],
                "num_features": rep["num_features"],
                "group_column": rep["group_column"],
                "split_protocol": rep["split_protocol"],
                "source_file": f"results/metrics/datasets/{did}.json",
            }
            for did, rep in all_reports.items()
        ],
        "honesty_notes": [
            "WUSTL-EHMS-2020 uses 31 features and reports both row-stratified split and Block_ID session-group ablation (~19.5% Attack F1).",
            "ECU-IoHT uses 15 zero-leakage header/syntax features over chronological 30s GroupShuffleSplit windows (no Data Injection class in ECU-IoHT).",
            "CICIoMT2024 uses native 45 flow features over official capture-disjoint WiFi + MQTT CSVs; Bluetooth subset is absent on disk.",
        ],
    }
    index_path = project_root / "results" / "metrics" / "datasets_overview.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)
    print(f"[MultiDataset] Saved index summary: {index_path}")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-dataset Centralized + Flower FL evaluations.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        choices=list(DEFAULT_DATASETS),
        help="Subset of datasets to evaluate.",
    )
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    args = parser.parse_args()
    run_all_datasets(tuple(args.datasets), project_root=Path(args.project_root))


if __name__ == "__main__":
    main()
