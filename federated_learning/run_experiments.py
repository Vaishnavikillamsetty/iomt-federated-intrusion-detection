"""
Runs the full experiment grid for the federated LightGBM + Flower IDS described in the abstract.

For every dataset (WUSTL-EHMS-2020 primary, ECU-IoHT and CICIoMT2024 cross-domain),
task (binary, multiclass), client partition (IID, non-IID Dirichlet 0.5) and privacy level
(epsilon = 1, 5, 10 and no DP), it trains a model with Flower + SecAgg+ and records:
accuracy / F1 / ROC-AUC, per-attack detection, the privacy guarantee, communication
and timing. It also trains a centralized LightGBM on the same split as a reference.

Every run is saved to `results/metrics/fedlgbm/runs/<key>.json` and skipped if it exists,
so an interrupted sweep can be resumed. The summary goes to
`results/metrics/fedlgbm/summary.json`.

Usage:
    python federated_learning/run_experiments.py                 # full grid
    python federated_learning/run_experiments.py --quick         # WUSTL only, IID, eps 10
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_DEDUP_LOGS", "0")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.fedlgbm import FedLGBMModel, TrainingConfig, evaluate_model  # noqa: E402
from federated_learning.fl_data import DATASETS, PreparedDataset, prepare_dataset  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "metrics" / "fedlgbm"
RUNS_DIR = OUT_DIR / "runs"
MODELS_DIR = PROJECT_ROOT / "models" / "fedlgbm"
HEADLINE_EPSILON = 10.0
EPSILONS = (1.0, 5.0, 10.0, math.inf)

# Abstract attack vectors -> the real labels each dataset contains (see data/LABEL_MAP.md).
ABSTRACT_ATTACKS: Dict[str, Dict[str, List[str]]] = {
    "DDoS": {
        "wustl_ehms": [],
        "ecu_ioht": ["Smurf Attack", "DoS Attack"],
        "ciciomt2024": [
            "MQTT-DDoS-Connect_Flood",
            "MQTT-DDoS-Publish_Flood",
            "MQTT-DoS-Connect_Flood",
            "MQTT-DoS-Publish_Flood",
            "TCP_IP-DDoS-ICMP",
            "TCP_IP-DDoS-SYN",
            "TCP_IP-DDoS-TCP",
            "TCP_IP-DDoS-UDP",
            "TCP_IP-DoS-ICMP",
            "TCP_IP-DoS-SYN",
            "TCP_IP-DoS-TCP",
            "TCP_IP-DoS-UDP",
        ],
    },
    "Data Injection": {
        "wustl_ehms": ["Data Alteration"],
        "ecu_ioht": [],
        "ciciomt2024": ["MQTT-Malformed_Data"],
    },
    "Man-in-the-Middle (MitM)": {
        "wustl_ehms": ["Spoofing"],
        "ecu_ioht": ["ARP Spoofing"],
        "ciciomt2024": ["ARP_Spoofing"],
    },
}


def default_config(epsilon: float, seed: int = 42) -> TrainingConfig:
    """Tuned settings. Under DP, fewer and shallower trees spend the privacy budget better."""
    if math.isfinite(epsilon):
        return TrainingConfig(
            num_iterations=20,
            max_depth=5,
            features_per_level=8,
            n_bins=255,
            learning_rate=0.3,
            reg_lambda=20.0,
            min_child_hess=20.0,
            sample_rate=1.0,
            target_epsilon=float(epsilon),
            seed=seed,
        )
    return TrainingConfig(
        num_iterations=80,
        max_depth=6,
        features_per_level=16,
        n_bins=255,
        learning_rate=0.3,
        reg_lambda=1.0,
        min_child_hess=1.0,
        sample_rate=1.0,
        target_epsilon=None,
        seed=seed,
    )


def eps_label(eps: float) -> str:
    return "inf" if not math.isfinite(eps) else f"{eps:g}"


def run_key(ds: str, task: str, partition: str, eps: float, seed: int, secagg: bool = True) -> str:
    return f"{ds}__{task}__{partition}__eps{eps_label(eps)}__seed{seed}" + ("" if secagg else "__nosecagg")


def per_attack_detection(model: FedLGBMModel, data: PreparedDataset, task: str) -> Dict[str, Any]:
    """Share of each original attack label that the model flags as an attack (binary) or
    assigns to the right attack family (multiclass)."""
    if len(data.test_original_labels) != len(data.X_test):
        return {}
    prob = model.predict_proba(data.X_test)
    if task == "binary":
        flagged = prob >= 0.5
    else:
        pred = np.argmax(prob, axis=1)
    out: Dict[str, Any] = {}
    for label in sorted(set(data.test_original_labels.tolist())):
        m = data.test_original_labels == label
        n = int(m.sum())
        if task == "binary":
            rate = float(np.mean(flagged[m]))
            is_normal = bool(np.all(data.y_test_bin[m] == 0))
            out[label] = {
                "support": n,
                "metric": "false_alarm_rate" if is_normal else "detection_rate",
                "value": rate,
            }
        else:
            out[label] = {"support": n, "metric": "correct_family_rate", "value": float(np.mean(pred[m] == data.y_test_multi[m]))}
    return out


def train_centralized_reference(data: PreparedDataset, task: str, seed: int = 42) -> Dict[str, Any]:
    """Plain LightGBM on the pooled training set (no federation, no privacy) for comparison."""
    import lightgbm as lgb

    from federated_learning.multi_dataset import _compute_binary_metrics, _compute_multiclass_metrics

    y = data.labels(task, "train")
    params: Dict[str, Any] = {"verbose": -1, "seed": seed, "num_threads": 2, "learning_rate": 0.1}
    weight = None
    if task == "binary":
        params["objective"] = "binary"
    else:
        k = data.num_classes(task)
        params.update(objective="multiclass", num_class=k)
        freq = np.bincount(y, minlength=k) / len(y)
        w = np.sqrt(1.0 / (k * np.maximum(freq, 1e-12)))
        weight = (w / w.max())[y]
    t0 = time.perf_counter()
    booster = lgb.train(params, lgb.Dataset(data.X_train, y, weight=weight), num_boost_round=200)
    fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    prob = np.asarray(booster.predict(data.X_test), dtype=np.float64)
    el = time.perf_counter() - t1
    yt = data.labels(task, "test")
    m = _compute_binary_metrics(yt, prob, el) if task == "binary" else _compute_multiclass_metrics(yt, prob, data.task_class_names(task), el)
    m["training_time_sec"] = fit
    return m


def run_one(ds: str, task: str, partition: str, eps: float, seed: int, secagg: bool = True, force: bool = False) -> Dict[str, Any]:
    from federated_learning.flower_app import RunSpec, run_federated

    key = run_key(ds, task, partition, eps, seed, secagg)
    path = RUNS_DIR / f"{key}.json"
    if path.exists() and not force:
        return json.loads(path.read_text())
    data = prepare_dataset(ds, random_state=seed)
    cfg = default_config(eps, seed)
    spec = RunSpec(dataset_id=ds, task=task, partition=partition, seed=seed)
    print(f"[run] {key} ...", flush=True)
    res = run_federated(spec, cfg, secure_aggregation=secagg)
    metrics = evaluate_model(res.model, data.X_test, data.labels(task, "test"), data.task_class_names(task))
    model_dir = MODELS_DIR / ds / task / partition
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"eps{eps_label(eps)}_seed{seed}{'' if secagg else '_nosecagg'}.txt"
    model_path.write_text(res.model.to_lightgbm_text())
    record = {
        "key": key,
        "dataset": ds,
        "task": task,
        "partition": partition,
        "epsilon": eps_label(eps),
        "seed": seed,
        "metrics": metrics,
        "per_attack": per_attack_detection(res.model, data, task),
        "model_file": str(model_path.relative_to(PROJECT_ROOT)),
        "model_file_kb": round(model_path.stat().st_size / 1024.0, 1),
        "meta": res.meta,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=float))
    headline = metrics.get("f1_score", metrics.get("macro_f1"))
    print(f"[run] {key}: F1={headline:.4f} wall={res.meta['wall_time_sec']}s", flush=True)
    return record


def abstract_attack_table(records: List[Dict[str, Any]], epsilon: str) -> Dict[str, Any]:
    """Detection rate of each abstract attack vector per dataset (binary, IID, given epsilon)."""
    table: Dict[str, Any] = {}
    for attack, by_ds in ABSTRACT_ATTACKS.items():
        table[attack] = {}
        for ds, labels in by_ds.items():
            rec = next(
                (r for r in records if r["dataset"] == ds and r["task"] == "binary" and r["partition"] == "iid" and r["epsilon"] == epsilon and r["seed"] == 42 and not r["key"].endswith("nosecagg")),
                None,
            )
            if not labels:
                table[attack][ds] = "not present in this dataset"
                continue
            if rec is None or not rec.get("per_attack"):
                table[attack][ds] = "not run"
                continue
            present = [lb for lb in labels if lb in rec["per_attack"]]
            sup = sum(rec["per_attack"][lb]["support"] for lb in present)
            hit = sum(rec["per_attack"][lb]["value"] * rec["per_attack"][lb]["support"] for lb in present)
            table[attack][ds] = {"test_records": int(sup), "detection_rate": float(hit / sup) if sup else None, "labels": present}
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"])
    ap.add_argument("--partitions", nargs="+", default=["iid", "non_iid"])
    ap.add_argument("--epsilons", nargs="+", type=float, default=list(EPSILONS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--secagg-ablation", action="store_true", help="also run the headline setting without SecAgg+")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary.json from saved runs")
    args = ap.parse_args()
    if args.summary_only:
        args.datasets = []
    if args.quick:
        args.datasets, args.tasks, args.partitions, args.epsilons = ["wustl_ehms"], ["binary"], ["iid"], [HEADLINE_EPSILON]

    records: List[Dict[str, Any]] = []
    centralized: Dict[str, Any] = {}
    for ds in args.datasets:
        data = prepare_dataset(ds)
        for task in args.tasks:
            centralized[f"{ds}__{task}"] = train_centralized_reference(data, task)
            for partition in args.partitions:
                for eps in args.epsilons:
                    for seed in args.seeds:
                        records.append(run_one(ds, task, partition, eps, seed, force=args.force))
            if args.secagg_ablation:
                records.append(run_one(ds, task, "iid", HEADLINE_EPSILON, 42, secagg=False, force=args.force))

    # Merge with any runs saved earlier so the summary always covers everything on disk.
    on_disk = {p.stem: json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))}
    for r in records:
        on_disk[r["key"]] = r
    all_records = list(on_disk.values())
    summary = {
        "headline_epsilon": eps_label(HEADLINE_EPSILON),
        "centralized_reference_lightgbm": centralized,
        "abstract_attack_vectors_at_headline_epsilon": abstract_attack_table(all_records, eps_label(HEADLINE_EPSILON)),
        "abstract_attack_vectors_without_dp": abstract_attack_table(all_records, "inf"),
        "runs": [
            {
                "key": r["key"],
                "dataset": r["dataset"],
                "task": r["task"],
                "partition": r["partition"],
                "epsilon": r["epsilon"],
                "seed": r["seed"],
                "achieved_epsilon": r["meta"]["differential_privacy"]["achieved_epsilon"],
                "secure_aggregation": r["meta"]["secure_aggregation"],
                "accuracy": r["metrics"]["accuracy"],
                "f1": r["metrics"].get("f1_score"),
                "macro_f1": r["metrics"].get("macro_f1"),
                "roc_auc": r["metrics"].get("roc_auc", r["metrics"].get("roc_auc_ovr_macro")),
                "per_class_f1": {k: v["f1_score"] for k, v in r["metrics"].get("per_class_metrics", {}).items()},
                "model_file_kb": r["model_file_kb"],
                "communication_kb": r["meta"]["communication_kb"],
                "wall_time_sec": r["meta"]["wall_time_sec"],
                "mean_client_compute_ms_per_round": r["meta"]["mean_client_compute_ms_per_round"],
            }
            for r in sorted(all_records, key=lambda x: x["key"])
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "summary.json"
    if centralized:
        prev = json.loads(out.read_text()) if out.exists() else {}
        merged = dict(prev.get("centralized_reference_lightgbm", {}))
        merged.update(centralized)
        summary["centralized_reference_lightgbm"] = merged
    out.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[summary] {len(all_records)} runs -> {out}")


if __name__ == "__main__":
    main()
