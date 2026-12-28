"""
PURPOSE: Compares LightGBM with four other tree models: score, speed and memory.
WHY:     It answers the question "why did you choose LightGBM?".

Model Efficiency & Accuracy Benchmark on WUSTL-EHMS-2020 .

Reuses the exact canonical stratified split (dataset/processed/train.csv and
dataset/processed/test.csv, 31 features from feature_names.json, validation random_state=42)
to compare LightGBM, XGBoost, RandomForest, ExtraTrees, and DecisionTree across 5 seeds.

Each (model, seed) trial executes in an isolated Python subprocess so psutil peak RSS
and tracemalloc measurements remain uncontaminated by prior models or cached heaps.
Outputs:
- results/model_efficiency.json
- results/model_efficiency.csv
"""

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_ORDER = ("LightGBM", "XGBoost", "RandomForest", "ExtraTrees", "DecisionTree")
BENCHMARK_SEEDS = (42, 43, 44, 45, 46)
SPLIT_RANDOM_STATE = 42
VALIDATION_FRACTION = 0.20
N_SINGLE_LATENCY_RUNS = 250
N_BATCH500_LATENCY_RUNS = 40
BATCH_LATENCY_SIZE = 500


def load_wustl_benchmark_split(
    project_root: Path = PROJECT_ROOT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Loads the canonical WUSTL processed split and 80/20 train/val split."""
    train_path = project_root / "dataset" / "processed" / "train.csv"
    test_path = project_root / "dataset" / "processed" / "test.csv"
    fnames_path = project_root / "dataset" / "processed" / "feature_names.json"

    with open(fnames_path, "r", encoding="utf-8") as f:
        feature_cols = list(json.load(f)["features"])

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train_full = train_df[feature_cols].to_numpy(dtype=np.float64, copy=True)
    y_train_full = train_df["Label"].to_numpy(dtype=np.int32, copy=True)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64, copy=True)
    y_test = test_df["Label"].to_numpy(dtype=np.int32, copy=True)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_FRACTION,
        stratify=y_train_full,
        random_state=SPLIT_RANDOM_STATE,
    )
    return X_tr, y_tr, X_val, y_val, X_test, y_test, feature_cols


def run_load_memory_worker(artifact_path: Path, project_root: Path = PROJECT_ROOT) -> Dict[str, float]:
    """
    Measures model-only memory in a clean subprocess with ML runtimes pre-imported:
    1) model_load_rss_delta_mb: process RSS delta across joblib.load(artifact_path)
    2) inference_tracemalloc_peak_mb: peak Python allocations during single + batch-500 inference
    3) model_only_memory_mb: model_load_rss_delta_mb + inference_tracemalloc_peak_mb
    """
    # Force-import estimator modules up front so one-time C++/Python library loading
    # is excluded from the model artifact RSS delta.
    _ = (
        lgb.LGBMClassifier,
        xgb.XGBClassifier,
        RandomForestClassifier,
        ExtraTreesClassifier,
        DecisionTreeClassifier,
    )
    fnames_path = project_root / "dataset" / "processed" / "feature_names.json"
    with open(fnames_path, "r", encoding="utf-8") as f:
        feature_cols = list(json.load(f)["features"])
    test_df = pd.read_csv(project_root / "dataset" / "processed" / "test.csv")
    X_batch = np.array(
        test_df[feature_cols].iloc[:BATCH_LATENCY_SIZE].to_numpy(dtype=np.float64, copy=True),
        copy=True,
    )
    del test_df
    gc.collect()

    proc = psutil.Process(os.getpid())
    rss_before_load = int(proc.memory_info().rss)
    loaded_clf = joblib.load(artifact_path)
    gc.collect()
    rss_after_load = int(proc.memory_info().rss)
    model_load_rss_delta_mb = float(max(0, rss_after_load - rss_before_load) / (1024.0 * 1024.0))

    tracemalloc.start()
    try:
        for i in range(50):
            _ = loaded_clf.predict_proba(X_batch[i : i + 1])
        for _ in range(10):
            _ = loaded_clf.predict_proba(X_batch)
        _, infer_peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    inference_tracemalloc_peak_mb = float(infer_peak_bytes / (1024.0 * 1024.0))
    return {
        "model_load_rss_delta_mb": model_load_rss_delta_mb,
        "inference_tracemalloc_peak_mb": inference_tracemalloc_peak_mb,
        "model_only_memory_mb": float(model_load_rss_delta_mb + inference_tracemalloc_peak_mb),
    }


def _build_and_fit_model(
    model_name: str,
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Any:
    """Fits the requested tree classifier deterministically with single-thread CPU parity."""
    if model_name == "LightGBM":
        clf = lgb.LGBMClassifier(
            objective="binary",
            metric=["binary_logloss", "auc"],
            boosting_type="gbdt",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=1,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=25, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        return clf

    if model_name == "XGBoost":
        pos_count = int(np.sum(y_tr == 1))
        neg_count = int(np.sum(y_tr == 0))
        scale_pos = float(neg_count / pos_count) if pos_count > 0 else 1.0
        clf = xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            early_stopping_rounds=25,
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return clf

    if model_name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_tr, y_tr)
        return clf

    if model_name == "ExtraTrees":
        clf = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_tr, y_tr)
        return clf

    if model_name == "DecisionTree":
        clf = DecisionTreeClassifier(
            max_depth=None,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        return clf

    raise ValueError(f"Unknown model_name: {model_name}")


def run_single_trial(model_name: str, seed: int, project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Executes one isolated benchmark trial and returns raw measurements."""
    X_tr, y_tr, X_val, y_val, X_test, y_test, _ = load_wustl_benchmark_split(project_root)

    proc = psutil.Process(os.getpid())
    rss_before = int(proc.memory_info().rss)
    peak_rss = rss_before
    stop_evt = threading.Event()

    def _sample_rss() -> None:
        nonlocal peak_rss
        while not stop_evt.is_set():
            cur = int(proc.memory_info().rss)
            if cur > peak_rss:
                peak_rss = cur
            stop_evt.wait(0.002)

    sampler = threading.Thread(target=_sample_rss, daemon=True)
    tracemalloc.start()
    sampler.start()

    train_start = time.perf_counter()
    try:
        clf = _build_and_fit_model(model_name, seed, X_tr, y_tr, X_val, y_val)
    finally:
        train_elapsed_sec = time.perf_counter() - train_start
        stop_evt.set()
        sampler.join(timeout=1.0)
        cur_rss = int(proc.memory_info().rss)
        if cur_rss > peak_rss:
            peak_rss = cur_rss
        _, tracemalloc_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        joblib_file = tmp_path / f"{model_name}_{seed}.joblib"
        joblib.dump(clf, joblib_file, compress=0)
        serialized_size_kb = float(joblib_file.stat().st_size / 1024.0)

        native_size_kb: float | None = None
        if model_name == "LightGBM":
            txt_file = tmp_path / f"{model_name}_{seed}.txt"
            clf.booster_.save_model(str(txt_file))
            native_size_kb = float(txt_file.stat().st_size / 1024.0)
        elif model_name == "XGBoost":
            ubj_file = tmp_path / f"{model_name}_{seed}.ubj"
            clf.save_model(str(ubj_file))
            native_size_kb = float(ubj_file.stat().st_size / 1024.0)

        load_proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--load-worker",
                "--artifact-path",
                str(joblib_file),
                "--project-root",
                str(project_root),
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=True,
        )
        load_line = [ln for ln in load_proc.stdout.splitlines() if ln.startswith("LOAD_MEM_RESULT:")][-1]
        load_mem = json.loads(load_line.split("LOAD_MEM_RESULT:", 1)[1])

    # Warmup inference paths
    for i in range(20):
        _ = clf.predict_proba(X_test[i : i + 1])
    for i in range(5):
        start_idx = (i * BATCH_LATENCY_SIZE) % (len(X_test) - BATCH_LATENCY_SIZE)
        _ = clf.predict_proba(X_test[start_idx : start_idx + BATCH_LATENCY_SIZE])

    # Single-record latency (batch=1)
    single_times_ms: List[float] = []
    n_test = len(X_test)
    for i in range(N_SINGLE_LATENCY_RUNS):
        row = X_test[i % n_test : (i % n_test) + 1]
        t0 = time.perf_counter()
        _ = clf.predict_proba(row)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch-500 latency
    batch_times_ms: List[float] = []
    max_start = n_test - BATCH_LATENCY_SIZE
    for i in range(N_BATCH500_LATENCY_RUNS):
        start_idx = (i * 79) % (max_start + 1)
        batch_slice = X_test[start_idx : start_idx + BATCH_LATENCY_SIZE]
        t0 = time.perf_counter()
        _ = clf.predict_proba(batch_slice)
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Full held-out test metrics
    y_prob = np.asarray(clf.predict_proba(X_test)[:, 1], dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    return {
        "model": model_name,
        "seed": int(seed),
        "serialized_model_size_kb": serialized_size_kb,
        "native_model_size_kb": native_size_kb,
        "model_only_memory_mb": load_mem["model_only_memory_mb"],
        "model_load_rss_delta_mb": load_mem["model_load_rss_delta_mb"],
        "inference_tracemalloc_peak_mb": load_mem["inference_tracemalloc_peak_mb"],
        "peak_rss_mb": float(peak_rss / (1024.0 * 1024.0)),
        "peak_training_ram_delta_mb": float(max(0, peak_rss - rss_before) / (1024.0 * 1024.0)),
        "peak_tracemalloc_mb": float(tracemalloc_peak_bytes / (1024.0 * 1024.0)),
        "training_time_sec": float(train_elapsed_sec),
        "inference_single_p50_ms": float(np.percentile(single_times_ms, 50)),
        "inference_single_p95_ms": float(np.percentile(single_times_ms, 95)),
        "inference_batch500_p50_ms": float(np.percentile(batch_times_ms, 50)),
        "inference_batch500_p95_ms": float(np.percentile(batch_times_ms, 95)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "attack_f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
    }


def _aggregate_trials(model_name: str, trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes mean and sample std (ddof=1) across 5 seeds for one model."""
    metric_keys = [
        "serialized_model_size_kb",
        "model_only_memory_mb",
        "model_load_rss_delta_mb",
        "inference_tracemalloc_peak_mb",
        "peak_rss_mb",
        "peak_training_ram_delta_mb",
        "peak_tracemalloc_mb",
        "training_time_sec",
        "inference_single_p50_ms",
        "inference_single_p95_ms",
        "inference_batch500_p50_ms",
        "inference_batch500_p95_ms",
        "accuracy",
        "precision",
        "recall",
        "attack_f1",
        "roc_auc",
        "pr_auc",
    ]

    summary: Dict[str, Any] = {
        "model": model_name,
        "num_seeds": len(trials),
        "seeds": [int(t["seed"]) for t in trials],
        "metrics": {},
    }
    native_sizes = [t["native_model_size_kb"] for t in trials if t.get("native_model_size_kb") is not None]
    if native_sizes:
        summary["native_model_size_kb"] = {
            "mean": float(statistics.mean(native_sizes)),
            "std": float(statistics.stdev(native_sizes)) if len(native_sizes) > 1 else 0.0,
        }

    for key in metric_keys:
        vals = [float(t[key]) for t in trials]
        summary["metrics"][key] = {
            "mean": float(statistics.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "values": vals,
        }

    summary["per_seed_trials"] = trials
    return summary


def run_benchmark(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Runs all 5 models x 5 seeds in isolated subprocesses and writes JSON + CSV."""
    script_path = Path(__file__).resolve()
    X_tr, y_tr, X_val, y_val, X_test, y_test, feature_cols = load_wustl_benchmark_split(project_root)

    all_summaries: List[Dict[str, Any]] = []
    for model_name in MODELS_ORDER:
        trials: List[Dict[str, Any]] = []
        print(f"\n[Benchmark] Running {model_name} across seeds {list(BENCHMARK_SEEDS)}...")
        for seed in BENCHMARK_SEEDS:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--worker",
                    "--model",
                    model_name,
                    "--seed",
                    str(seed),
                    "--project-root",
                    str(project_root),
                ],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=True,
            )
            payload_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("WORKER_RESULT:")][-1]
            trial = json.loads(payload_line.split("WORKER_RESULT:", 1)[1])
            trials.append(trial)
            print(
                f"  seed={seed} | size={trial['serialized_model_size_kb']:.1f} KB | "
                f"model_mem={trial['model_only_memory_mb']:.2f} MB "
                f"(load_dRSS={trial['model_load_rss_delta_mb']:.2f}, infer_tm={trial['inference_tracemalloc_peak_mb']:.2f}) | "
                f"RSS={trial['peak_rss_mb']:.1f} MB | "
                f"fit={trial['training_time_sec']:.3f}s | "
                f"1rec_p50={trial['inference_single_p50_ms']:.3f}ms | "
                f"b500_p50={trial['inference_batch500_p50_ms']:.3f}ms | "
                f"F1={trial['attack_f1']*100:.2f}%"
            )
        all_summaries.append(_aggregate_trials(model_name, trials))

    # Build honest comparative findings (never cherry-pick or omit unfavorable comparisons)
    lgb_entry = next(m for m in all_summaries if m["model"] == "LightGBM")["metrics"]
    observations: List[str] = []

    min_size = min(all_summaries, key=lambda m: m["metrics"]["serialized_model_size_kb"]["mean"])
    observations.append(
        f"Smallest serialized joblib artifact: {min_size['model']} "
        f"({min_size['metrics']['serialized_model_size_kb']['mean']:.2f} KB) vs. LightGBM "
        f"({lgb_entry['serialized_model_size_kb']['mean']:.2f} KB)."
    )

    min_model_mem = min(all_summaries, key=lambda m: m["metrics"]["model_only_memory_mb"]["mean"])
    observations.append(
        f"Lowest model-only memory (load RSS delta + inference tracemalloc peak): {min_model_mem['model']} "
        f"({min_model_mem['metrics']['model_only_memory_mb']['mean']:.3f} MB: load_delta="
        f"{min_model_mem['metrics']['model_load_rss_delta_mb']['mean']:.3f} MB + infer_tm="
        f"{min_model_mem['metrics']['inference_tracemalloc_peak_mb']['mean']:.3f} MB) vs. LightGBM "
        f"({lgb_entry['model_only_memory_mb']['mean']:.3f} MB: load_delta="
        f"{lgb_entry['model_load_rss_delta_mb']['mean']:.3f} MB + infer_tm="
        f"{lgb_entry['inference_tracemalloc_peak_mb']['mean']:.3f} MB)."
    )

    min_rss = min(all_summaries, key=lambda m: m["metrics"]["peak_rss_mb"]["mean"])
    observations.append(
        f"Lowest total peak process RSS during training (includes ~140 MB Python/runtime baseline): {min_rss['model']} "
        f"({min_rss['metrics']['peak_rss_mb']['mean']:.2f} MB) vs. LightGBM "
        f"({lgb_entry['peak_rss_mb']['mean']:.2f} MB)."
    )

    min_single = min(all_summaries, key=lambda m: m["metrics"]["inference_single_p50_ms"]["mean"])
    min_batch = min(all_summaries, key=lambda m: m["metrics"]["inference_batch500_p50_ms"]["mean"])
    observations.append(
        f"Fastest single-record p50 latency: {min_single['model']} "
        f"({min_single['metrics']['inference_single_p50_ms']['mean']:.4f} ms) vs. LightGBM "
        f"({lgb_entry['inference_single_p50_ms']['mean']:.4f} ms). Fastest batch-500 p50 latency: "
        f"{min_batch['model']} ({min_batch['metrics']['inference_batch500_p50_ms']['mean']:.4f} ms) "
        f"vs. LightGBM ({lgb_entry['inference_batch500_p50_ms']['mean']:.4f} ms)."
    )

    best_f1 = max(all_summaries, key=lambda m: m["metrics"]["attack_f1"]["mean"])
    observations.append(
        f"Highest Attack F1 on held-out test set: {best_f1['model']} "
        f"({best_f1['metrics']['attack_f1']['mean']*100:.2f}% +/- "
        f"{best_f1['metrics']['attack_f1']['std']*100:.2f}%) vs. LightGBM "
        f"({lgb_entry['attack_f1']['mean']*100:.2f}% +/- "
        f"{lgb_entry['attack_f1']['std']*100:.2f}%)."
    )

    report = {
        "benchmark_name": "WUSTL-EHMS-2020 Tree Model Efficiency & Accuracy Benchmark",
        "dataset": "WUSTL-EHMS-2020",
        "split_protocol": {
            "train_csv": "dataset/processed/train.csv",
            "test_csv": "dataset/processed/test.csv",
            "split_random_state": SPLIT_RANDOM_STATE,
            "validation_fraction": VALIDATION_FRACTION,
            "train_samples": int(len(X_tr)),
            "validation_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "num_features": len(feature_cols),
        },
        "measurement_methodology": {
            "seeds": list(BENCHMARK_SEEDS),
            "process_isolation": "fresh Python subprocess per (model, seed) trial",
            "n_jobs": 1,
            "serialized_format": "joblib (uncompressed compress=0)",
            "memory_note": (
                "model_only_memory_mb = model_load_rss_delta_mb (RSS delta across joblib.load in a clean subprocess "
                "with libraries pre-imported) + inference_tracemalloc_peak_mb (tracemalloc peak during single + batch-500 inference). "
                "peak_rss_mb tracks full OS process RSS during training (includes ~140 MB Python/runtime baseline)."
            ),
            "single_record_runs": N_SINGLE_LATENCY_RUNS,
            "batch500_runs": N_BATCH500_LATENCY_RUNS,
        },
        "models": all_summaries,
        "honesty_observations": observations,
    }

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "model_efficiency.json"
    csv_path = results_dir / "model_efficiency.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    csv_fields = [
        "model",
        "num_seeds",
        "serialized_model_size_kb_mean",
        "serialized_model_size_kb_std",
        "model_only_memory_mb_mean",
        "model_only_memory_mb_std",
        "model_load_rss_delta_mb_mean",
        "model_load_rss_delta_mb_std",
        "inference_tracemalloc_peak_mb_mean",
        "inference_tracemalloc_peak_mb_std",
        "peak_rss_mb_mean",
        "peak_rss_mb_std",
        "peak_training_ram_delta_mb_mean",
        "peak_training_ram_delta_mb_std",
        "peak_tracemalloc_mb_mean",
        "peak_tracemalloc_mb_std",
        "training_time_sec_mean",
        "training_time_sec_std",
        "inference_single_p50_ms_mean",
        "inference_single_p50_ms_std",
        "inference_single_p95_ms_mean",
        "inference_single_p95_ms_std",
        "inference_batch500_p50_ms_mean",
        "inference_batch500_p50_ms_std",
        "inference_batch500_p95_ms_mean",
        "inference_batch500_p95_ms_std",
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "attack_f1_mean",
        "attack_f1_std",
        "roc_auc_mean",
        "roc_auc_std",
        "pr_auc_mean",
        "pr_auc_std",
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for entry in all_summaries:
            m = entry["metrics"]
            row: Dict[str, Any] = {"model": entry["model"], "num_seeds": entry["num_seeds"]}
            for key, stats in m.items():
                row[f"{key}_mean"] = round(stats["mean"], 6)
                row[f"{key}_std"] = round(stats["std"], 6)
            writer.writerow(row)

    print(f"\n[Benchmark] Saved JSON: {json_path}")
    print(f"[Benchmark] Saved CSV:  {csv_path}")
    print("\n--- Honest Findings ---")
    for obs in observations:
        print(f" * {obs}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LightGBM vs standard tree models on WUSTL-EHMS-2020.")
    parser.add_argument("--worker", action="store_true", help="Internal flag to run a single isolated trial.")
    parser.add_argument("--load-worker", action="store_true", help="Internal flag to measure clean model-load RSS + inference tracemalloc.")
    parser.add_argument("--artifact-path", type=str, help="Serialized joblib artifact path for --load-worker.")
    parser.add_argument("--model", type=str, help="Model name when --worker is specified.")
    parser.add_argument("--seed", type=int, help="Random seed when --worker is specified.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    args = parser.parse_args()

    if args.load_worker:
        if not args.artifact_path:
            parser.error("--load-worker requires --artifact-path")
        mem_res = run_load_memory_worker(Path(args.artifact_path), Path(args.project_root))
        print("LOAD_MEM_RESULT:" + json.dumps(mem_res))
        return

    if args.worker:
        if not args.model or args.seed is None:
            parser.error("--worker requires --model and --seed")
        trial = run_single_trial(args.model, args.seed, Path(args.project_root))
        print("WORKER_RESULT:" + json.dumps(trial))
        return

    run_benchmark(Path(args.project_root))


if __name__ == "__main__":
    main()
