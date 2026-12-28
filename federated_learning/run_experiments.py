"""
PURPOSE: Trains and tests every federated model of the project, one after another.
WHY:     The result tables need the same test for all datasets, splits and privacy levels.
HOW:     For each dataset, each task (binary, multiclass), each split (IID, Non-IID) and each
         epsilon (1, 5, 10, no noise):
         1. train with Flower and SecAgg+
         2. test on unseen records
         3. save the model in models/fedlgbm/ and the scores in results/metrics/fedlgbm/runs/
         A run that is already saved is skipped, so a stopped run can be continued.
         At the end everything is collected in results/metrics/fedlgbm/summary.json.

RUN:
    python federated_learning/run_experiments.py                 # everything (slow)
    python federated_learning/run_experiments.py --quick         # one short run (WUSTL)

VIVA: What do you compare the federated model with?
      With a normal LightGBM trained on all records in one place, using the same test records.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")
os.environ.setdefault("RAY_DEDUP_LOGS", "0")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.fedlgbm import FedLGBMModel, default_config, evaluate_model  # noqa: E402
from federated_learning.fl_data import DATASETS, PreparedDataset, prepare_dataset  # noqa: E402
from federated_learning.scores import binary_scores, multiclass_scores  # noqa: E402

OUT_DIR = PROJECT_ROOT / "results" / "metrics" / "fedlgbm"
RUNS_DIR = OUT_DIR / "runs"
MODELS_DIR = PROJECT_ROOT / "models" / "fedlgbm"
HEADLINE_EPSILON = 10.0
EPSILONS = (1.0, 5.0, 10.0, math.inf)

# The three attacks named in the abstract, and the label each dataset uses for them.
# An empty list means the dataset does not contain this attack (see data/LABEL_MAP.md).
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


def eps_label(eps: float) -> str:
    """PURPOSE: Epsilon as text for file names, for example "10" or "inf" (no noise)."""
    return "inf" if not math.isfinite(eps) else f"{eps:g}"


def run_key(ds: str, task: str, partition: str, eps: float, seed: int, secagg: bool = True) -> str:
    """PURPOSE: The name of one run. It is also the name of its result file."""
    return f"{ds}__{task}__{partition}__eps{eps_label(eps)}__seed{seed}" + ("" if secagg else "__nosecagg")


def per_attack_detection(model: FedLGBMModel, data: PreparedDataset, task: str) -> Dict[str, Any]:
    """
    PURPOSE: Shows how well the model finds EACH attack type, not only the average.
    OUTPUT:  For every label in the test data: number of records and a rate.
             - binary, attack records: share that was found (detection_rate)
             - binary, normal records: share that was wrongly called an attack (false_alarm_rate)
             - multiclass: share that got the correct type (correct_family_rate)
    """
    if len(data.test_original_labels) != len(data.X_test):
        return {}
    probability = model.predict_proba(data.X_test)

    rates: Dict[str, Any] = {}
    for label in sorted(set(data.test_original_labels.tolist())):
        rows = data.test_original_labels == label
        if task == "binary":
            is_normal = bool(np.all(data.y_test_bin[rows] == 0))
            metric = "false_alarm_rate" if is_normal else "detection_rate"
            value = float(np.mean(probability[rows] >= 0.5))
        else:
            metric = "correct_family_rate"
            value = float(np.mean(np.argmax(probability[rows], axis=1) == data.y_test_multi[rows]))
        rates[label] = {"support": int(rows.sum()), "metric": metric, "value": value}
    return rates


def train_centralized_reference(data: PreparedDataset, task: str, seed: int = 42) -> Dict[str, Any]:
    """
    PURPOSE: Trains a normal LightGBM on all records together, to compare with our method.
    WHY:     It shows what we lose (or not) by keeping the records private.
    """
    import lightgbm as lgb

    y_train, y_test = data.labels(task, "train"), data.labels(task, "test")
    params: Dict[str, Any] = {"verbose": -1, "seed": seed, "num_threads": 2, "learning_rate": 0.1}
    record_weight = None
    if task == "binary":
        params["objective"] = "binary"
    else:
        num_class = data.num_classes(task)
        params.update(objective="multiclass", num_class=num_class)
        # Rare attack types get more weight, the same rule as in server_trees.py.
        class_share = np.bincount(y_train, minlength=num_class) / len(y_train)
        class_weight = np.sqrt(1.0 / (num_class * np.maximum(class_share, 1e-12)))
        record_weight = (class_weight / class_weight.max())[y_train]

    start = time.perf_counter()
    booster = lgb.train(params, lgb.Dataset(data.X_train, y_train, weight=record_weight), num_boost_round=200)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    probability = np.asarray(booster.predict(data.X_test), dtype=np.float64)
    test_seconds = time.perf_counter() - start

    if task == "binary":
        scores = binary_scores(y_test, probability, test_seconds)
    else:
        scores = multiclass_scores(y_test, probability, data.task_class_names(task), test_seconds)
    scores["training_time_sec"] = training_seconds
    return scores


def run_one(
    ds: str, task: str, partition: str, eps: float, seed: int, secagg: bool = True, force: bool = False
) -> Dict[str, Any]:
    """
    PURPOSE: Trains, tests and saves ONE federated model.
    INPUT:   ds - dataset, task - binary or multiclass, partition - iid or non_iid,
             eps - privacy level, force=True - train again even if a result is saved
    OUTPUT:  The saved record with scores, privacy details and timing.
    """
    from federated_learning.flower_app import RunSpec, run_federated

    key = run_key(ds, task, partition, eps, seed, secagg)
    result_path = RUNS_DIR / f"{key}.json"
    if result_path.exists() and not force:
        return json.loads(result_path.read_text())

    data = prepare_dataset(ds, random_state=seed)
    spec = RunSpec(dataset_id=ds, task=task, partition=partition, seed=seed)
    print(f"[run] {key} ...", flush=True)
    result = run_federated(spec, default_config(eps, seed), secure_aggregation=secagg)
    metrics = evaluate_model(result.model, data.X_test, data.labels(task, "test"), data.task_class_names(task))

    model_dir = MODELS_DIR / ds / task / partition
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"eps{eps_label(eps)}_seed{seed}{'' if secagg else '_nosecagg'}.txt"
    model_path.write_text(result.model.to_lightgbm_text())

    record = {
        "key": key,
        "dataset": ds,
        "task": task,
        "partition": partition,
        "epsilon": eps_label(eps),
        "seed": seed,
        "metrics": metrics,
        "per_attack": per_attack_detection(result.model, data, task),
        "model_file": str(model_path.relative_to(PROJECT_ROOT)),
        "model_file_kb": round(model_path.stat().st_size / 1024.0, 1),
        "meta": result.meta,
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(record, indent=2, default=float))
    main_score = metrics.get("f1_score", metrics.get("macro_f1"))
    print(f"[run] {key}: F1={main_score:.4f} wall={result.meta['wall_time_sec']}s", flush=True)
    return record


def abstract_attack_table(records: List[Dict[str, Any]], epsilon: str) -> Dict[str, Any]:
    """
    PURPOSE: Shows how many DDoS, Data Injection and MitM records were found in each dataset.
    INPUT:   records - all saved runs, epsilon - which privacy level to show
    """
    table: Dict[str, Any] = {}
    for attack, labels_by_dataset in ABSTRACT_ATTACKS.items():
        table[attack] = {}
        for dataset_id, labels in labels_by_dataset.items():
            table[attack][dataset_id] = _attack_result(records, dataset_id, labels, epsilon)
    return table


def _attack_result(records: List[Dict[str, Any]], dataset_id: str, labels: List[str], epsilon: str) -> Any:
    """PURPOSE: One cell of the table: records of this attack, and the share that was found."""
    if not labels:
        return "not present in this dataset"
    key = f"{dataset_id}__binary__iid__eps{epsilon}__seed42"
    run = next((record for record in records if record["key"] == key), None)
    if run is None or not run.get("per_attack"):
        return "not run"

    present = [label for label in labels if label in run["per_attack"]]
    total = sum(run["per_attack"][label]["support"] for label in present)
    found = sum(run["per_attack"][label]["value"] * run["per_attack"][label]["support"] for label in present)
    return {"test_records": int(total), "detection_rate": float(found / total) if total else None, "labels": present}


def build_summary(records: List[Dict[str, Any]], centralized: Dict[str, Any]) -> Dict[str, Any]:
    """PURPOSE: Collects the most important numbers of all runs in one dictionary."""
    runs = []
    for record in sorted(records, key=lambda r: r["key"]):
        metrics, meta = record["metrics"], record["meta"]
        runs.append(
            {
                "key": record["key"],
                "dataset": record["dataset"],
                "task": record["task"],
                "partition": record["partition"],
                "epsilon": record["epsilon"],
                "seed": record["seed"],
                "achieved_epsilon": meta["differential_privacy"]["achieved_epsilon"],
                "secure_aggregation": meta["secure_aggregation"],
                "accuracy": metrics["accuracy"],
                "f1": metrics.get("f1_score"),
                "macro_f1": metrics.get("macro_f1"),
                "roc_auc": metrics.get("roc_auc", metrics.get("roc_auc_ovr_macro")),
                "per_class_f1": {
                    name: scores["f1_score"] for name, scores in metrics.get("per_class_metrics", {}).items()
                },
                "model_file_kb": record["model_file_kb"],
                "communication_kb": meta["communication_kb"],
                "wall_time_sec": meta["wall_time_sec"],
                "mean_client_compute_ms_per_round": meta["mean_client_compute_ms_per_round"],
            }
        )
    return {
        "headline_epsilon": eps_label(HEADLINE_EPSILON),
        "centralized_reference_lightgbm": centralized,
        "abstract_attack_vectors_at_headline_epsilon": abstract_attack_table(records, eps_label(HEADLINE_EPSILON)),
        "abstract_attack_vectors_without_dp": abstract_attack_table(records, "inf"),
        "runs": runs,
    }


def save_summary(new_records: List[Dict[str, Any]], centralized: Dict[str, Any]) -> None:
    """
    PURPOSE: Writes summary.json from the new runs and all runs that were saved earlier.
    WHY:     The website and results/FEDERATED_RESULTS.md read this one file.
    """
    saved = {path.stem: json.loads(path.read_text()) for path in sorted(RUNS_DIR.glob("*.json"))}
    for record in new_records:
        saved[record["key"]] = record

    summary_path = OUT_DIR / "summary.json"
    old_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    # Keep the old comparison scores for datasets that were not trained this time.
    centralized = {**old_summary.get("centralized_reference_lightgbm", {}), **centralized}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = build_summary(list(saved.values()), centralized)
    summary_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[summary] {len(saved)} runs -> {summary_path}")


def main() -> None:
    """PURPOSE: Reads the options, runs all chosen experiments and saves the summary."""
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
        args.datasets, args.tasks = ["wustl_ehms"], ["binary"]
        args.partitions, args.epsilons = ["iid"], [HEADLINE_EPSILON]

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

    save_summary(records, centralized)


if __name__ == "__main__":
    main()
