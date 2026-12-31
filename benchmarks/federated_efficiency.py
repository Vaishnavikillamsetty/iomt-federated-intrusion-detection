"""
PURPOSE: Speed and memory test of ONE gateway: our method against other tree models.
WHY:     The abstract says our method is made for small gateways, so we measure it.

Edge-gateway efficiency benchmark: federated LightGBM + Flower vs. standard tree-based models.

Question from the abstract: does the LightGBM + Flower integration lower memory overhead and
execution latency compared to standard tree-based models in the same federated setting?

Setting (binary, 3 IID clients, seed 42). WUSTL-EHMS-2020 is the default dataset;
`--dataset ecu_ioht` and `--dataset ciciomt2024` run the same test on the other two:
- FedLGBM (ours): the client side of `federated_learning/flower_app.py`, i.e. every round a
  client runs, with and without Differential Privacy. The server messages are recorded
  once and replayed so each client is measured on its own.
- Standard tree-based models in federated form: each client trains XGBoost, RandomForest,
  ExtraTrees or a DecisionTree on its own data and uploads the whole model; the server
  combines the 3 models by soft voting (the bagging approach used for trees in Flower).

Every measurement runs in its own subprocess pinned to ONE CPU core with single-threaded
math libraries. Peak resident memory (RSS) is checked against a 512 MB edge budget.
For a hard cgroup limit, run the same script in the Dockerfile with
`docker run --cpus=1 --memory=512m`.

Measured per method:
- client: peak RSS, memory overhead above the loaded data, compute time, bytes uploaded
- global model on the gateway: model size, RAM to load it, 1-record and 500-record latency,
  Attack F1 / ROC-AUC on the held-out test set

Output: results/federated_efficiency.json and .csv for WUSTL-EHMS-2020, and
        results/federated_efficiency_<dataset>.json and .csv for the other two datasets
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EDGE_MEMORY_BUDGET_MB = 512.0
# The workers run as separate processes, so they read the dataset from this variable.
DATASET = os.environ.get("IOMT_BENCHMARK_DATASET", "wustl_ehms")
TASK = "binary"
NUM_CLIENTS = 3
SEED = 42
METHODS = ("FedLGBM (SecAgg+ + DP eps=10)", "FedLGBM (SecAgg+, no DP)", "Fed-XGBoost", "Fed-RandomForest", "Fed-ExtraTrees", "Fed-DecisionTree")
N_SINGLE = 300
N_BATCH = 40


def _pin_one_core() -> None:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
    else:  # Windows / macOS fallback
        import psutil

        try:
            psutil.Process().cpu_affinity([0])
        except (AttributeError, psutil.Error):
            pass


class PeakRSS:
    """Samples this process's resident memory every 2 ms."""

    def __init__(self) -> None:
        import psutil

        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.002)

    def __enter__(self) -> "PeakRSS":
        self._t.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def _mb(x: float) -> float:
    return float(x) / (1024.0 * 1024.0)


def _fedlgbm_config(dp: bool):
    from federated_learning.run_experiments import default_config

    return default_config(10.0 if dp else float("inf"), SEED)


def _client_data(cid: int):
    from federated_learning.fl_data import make_partitions, prepare_dataset

    data = prepare_dataset(DATASET)
    idx = make_partitions(data, "iid", num_clients=NUM_CLIENTS, random_state=SEED)[cid]
    return data.X_train[idx], data.labels(TASK, "train")[idx]


# ---------------------------------------------------------------------------
# Step A: record the server messages of one FedLGBM training (driver side)
# ---------------------------------------------------------------------------

def record_server_messages(dp: bool, out: Path) -> Path:
    """Runs the federated algorithm once in-process and stores what the server broadcast."""
    from federated_learning.fedlgbm import ClientTrainer, TreeGrower, build_fine_grid, calibrate_noise
    from federated_learning.fl_data import prepare_dataset

    cfg = _fedlgbm_config(dp)
    data = prepare_dataset(DATASET)
    clients = []
    for cid in range(NUM_CLIENTS):
        X, y = _client_data(cid)
        clients.append(ClientTrainer(X, y, num_class=1, seed=cid))
    grower = TreeGrower(data.features, 1, cfg)
    noise = calibrate_noise(cfg, len(data.features))
    s_bins = noise["sigma_bins"] / NUM_CLIENTS**0.5
    s_tree = noise["sigma_tree"] / NUM_CLIENTS**0.5
    fine = build_fine_grid()
    counts = sum(c.fine_grid_counts(fine, s_bins) for c in clients)
    grower.set_bin_edges_from_counts(counts, fine, 3.0 * noise["sigma_bins"])
    messages: List[Dict[str, Any]] = [{"stage": "bins", "sigma": s_bins}]
    for c in clients:
        c.set_bin_edges(grower.bin_edges, grower.n_bins)
        c.set_class_weights(grower.class_weights)
    for rnd in range(2, grower.num_rounds + 1):
        it, depth = grower.step_of_round(rnd)
        fs = grower.begin_level(it, depth)
        text = grower.model.to_lightgbm_text()
        msg = {
            "stage": "level",
            "model_text": text,
            "growing": grower.growing_payload(),
            "depth": depth,
            "feature_subset": fs,
            "num_iterations": grower.model.num_iterations,
            "init_score": grower.model.init_score,
            "sigma": s_tree,
        }
        messages.append(msg)
        hists = []
        for c in clients:
            c.sync_global_model(text, grower.model.num_iterations, grower.model.init_score)
            hists.append(c.level_histogram(grower.growing, depth, fs, cfg.sample_rate, cfg.clip_norm, s_tree))
        grower.apply_level(depth, fs, np.sum(hists, axis=0))
    payload = {
        "messages": messages,
        "edges": grower.bin_edges,
        "n_bins": grower.n_bins,
        "class_weights": grower.class_weights,
        "sample_rate": cfg.sample_rate,
        "clip_norm": cfg.clip_norm,
        "model_text": grower.model.to_lightgbm_text(),
    }
    out.write_bytes(pickle.dumps(payload))
    return out


# ---------------------------------------------------------------------------
# Step B: workers (each runs in a fresh, 1-core subprocess)
# ---------------------------------------------------------------------------

def worker_fedlgbm_client(cid: int, messages_path: Path) -> Dict[str, Any]:
    import psutil

    from federated_learning.fedlgbm import ClientTrainer, TreeNode, build_fine_grid

    _pin_one_core()
    rec = pickle.loads(messages_path.read_bytes())
    X, y = _client_data(cid)
    rss_data = psutil.Process().memory_info().rss
    uploaded = 0
    t0 = time.perf_counter()
    with PeakRSS() as peak:
        trainer = ClientTrainer(X, y, num_class=1, seed=cid)
        fine = build_fine_grid()
        for msg in rec["messages"]:
            if msg["stage"] == "bins":
                upd = trainer.fine_grid_counts(fine, msg["sigma"])
                trainer.set_bin_edges(rec["edges"], rec["n_bins"])
                trainer.set_class_weights(rec["class_weights"])
            else:
                trainer.sync_global_model(msg["model_text"], msg["num_iterations"], msg["init_score"])
                growing = [TreeNode.from_dict(d) for d in msg["growing"]]
                upd = trainer.level_histogram(
                    growing, msg["depth"], msg["feature_subset"], rec["sample_rate"], rec["clip_norm"], msg["sigma"]
                )
            uploaded += int(upd.size) * 8
    compute = time.perf_counter() - t0
    return {
        "peak_rss_mb": _mb(peak.peak),
        "train_memory_overhead_mb": _mb(max(0, peak.peak - rss_data)),
        "compute_sec": compute,
        "rounds": len(rec["messages"]),
        "uploaded_kb": uploaded / 1024.0,
    }


def _fit_baseline(name: str, X: np.ndarray, y: np.ndarray):
    """
    PURPOSE: Trains one of the other tree models on the records of one gateway, with one CPU thread.
    INPUT:   name - XGBoost, RandomForest, ExtraTrees or DecisionTree. X, y - the records
    """
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    if name == "XGBoost":
        import xgboost as xgb

        attacks = int(np.sum(y_tr == 1))
        model = xgb.XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=(len(y_tr) - attacks) / attacks if attacks else 1.0,
            eval_metric="logloss",
            early_stopping_rounds=25,
            tree_method="hist",
            random_state=SEED,
            n_jobs=1,
            verbosity=0,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        return model

    if name == "RandomForest":
        model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)
    elif name == "ExtraTrees":
        model = ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)
    elif name == "DecisionTree":
        model = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(f"Unknown model name: {name}")
    return model.fit(X_tr, y_tr)


def worker_baseline_client(cid: int, name: str, out_model: Path) -> Dict[str, Any]:
    import psutil

    _pin_one_core()
    X, y = _client_data(cid)
    import lightgbm  # noqa: F401  (import cost outside the measured window)
    import sklearn.ensemble  # noqa: F401
    import xgboost  # noqa: F401

    rss_data = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    with PeakRSS() as peak:
        model = _fit_baseline(name, X, y)
        blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    compute = time.perf_counter() - t0
    out_model.write_bytes(blob)
    return {
        "peak_rss_mb": _mb(peak.peak),
        "train_memory_overhead_mb": _mb(max(0, peak.peak - rss_data)),
        "compute_sec": compute,
        "rounds": 1,
        "uploaded_kb": len(blob) / 1024.0,
    }


def worker_inference(kind: str, model_paths: List[Path]) -> Dict[str, Any]:
    import psutil
    from sklearn.metrics import f1_score, roc_auc_score

    from federated_learning.fl_data import prepare_dataset

    _pin_one_core()
    data = prepare_dataset(DATASET)
    X_test = np.ascontiguousarray(data.X_test, dtype=np.float32)
    y_test = data.labels(TASK, "test")
    import lightgbm as lgb
    import sklearn.ensemble  # noqa: F401
    import xgboost  # noqa: F401

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    if kind == "fedlgbm":
        booster = lgb.Booster(model_str=model_paths[0].read_text())

        def predict(X: np.ndarray) -> np.ndarray:
            return booster.predict(X)

        size_kb = model_paths[0].stat().st_size / 1024.0
    else:
        models = [pickle.loads(p.read_bytes()) for p in model_paths]

        def predict(X: np.ndarray) -> np.ndarray:
            return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

        size_kb = sum(p.stat().st_size for p in model_paths) / 1024.0
    predict(X_test[:1])  # warm-up
    load_mb = _mb(max(0, proc.memory_info().rss - rss0))

    single = []
    for i in range(N_SINGLE):
        row = X_test[i % len(X_test)].reshape(1, -1)
        t = time.perf_counter()
        predict(row)
        single.append((time.perf_counter() - t) * 1000.0)
    batch = []
    for i in range(N_BATCH):
        s = (i * 500) % max(1, len(X_test) - 500)
        t = time.perf_counter()
        predict(X_test[s : s + 500])
        batch.append((time.perf_counter() - t) * 1000.0)
    with PeakRSS() as peak:
        prob = predict(X_test)
    return {
        "global_model_size_kb": size_kb,
        "model_load_ram_mb": load_mb,
        "inference_peak_rss_mb": _mb(peak.peak),
        "latency_1_record_p50_ms": statistics.median(single),
        "latency_1_record_p95_ms": float(np.percentile(single, 95)),
        "latency_500_records_p50_ms": statistics.median(batch),
        "attack_f1": float(f1_score(y_test, prob >= 0.5)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
    }


def _spawn(args: List[str]) -> Dict[str, Any]:
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed: {' '.join(args)}\n{proc.stderr[-3000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_benchmark() -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for method in METHODS:
            print(f"[bench] {method}", flush=True)
            if method.startswith("FedLGBM"):
                dp = "DP" in method and "no DP" not in method
                msgs = record_server_messages(dp, tmp / f"msgs_{int(dp)}.pkl")
                clients = [_spawn(["fedlgbm-client", str(c), str(msgs)]) for c in range(NUM_CLIENTS)]
                model_path = tmp / f"fedlgbm_{int(dp)}.txt"
                model_path.write_text(pickle.loads(msgs.read_bytes())["model_text"])
                infer = _spawn(["inference", "fedlgbm", str(model_path)])
            else:
                name = method.replace("Fed-", "")
                paths = [tmp / f"{name}_{c}.pkl" for c in range(NUM_CLIENTS)]
                clients = [_spawn(["baseline-client", str(c), name, str(paths[c])]) for c in range(NUM_CLIENTS)]
                infer = _spawn(["inference", "baseline", *map(str, paths)])
            results[method] = {
                "client_peak_rss_mb_max": max(c["peak_rss_mb"] for c in clients),
                "client_train_memory_overhead_mb_mean": statistics.mean(c["train_memory_overhead_mb"] for c in clients),
                "client_compute_sec_mean": statistics.mean(c["compute_sec"] for c in clients),
                "client_uploaded_kb_mean": statistics.mean(c["uploaded_kb"] for c in clients),
                "federated_rounds": clients[0]["rounds"],
                "fits_512mb_edge_budget": max(c["peak_rss_mb"] for c in clients) <= EDGE_MEMORY_BUDGET_MB
                and infer["inference_peak_rss_mb"] <= EDGE_MEMORY_BUDGET_MB,
                **infer,
                "clients": clients,
            }
            r = results[method]
            print(
                f"   client overhead {r['client_train_memory_overhead_mb_mean']:.1f} MB, compute {r['client_compute_sec_mean']:.2f}s, "
                f"upload {r['client_uploaded_kb_mean']:.0f} KB | model {r['global_model_size_kb']:.0f} KB, load {r['model_load_ram_mb']:.1f} MB, "
                f"1-rec {r['latency_1_record_p50_ms']:.3f} ms | F1 {r['attack_f1']:.4f}",
                flush=True,
            )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("wustl_ehms", "ecu_ioht", "ciciomt2024"), default="wustl_ehms")
    ap.add_argument("--worker", nargs="+")
    args = ap.parse_args()
    if args.worker:
        kind, *rest = args.worker
        if kind == "fedlgbm-client":
            out = worker_fedlgbm_client(int(rest[0]), Path(rest[1]))
        elif kind == "baseline-client":
            out = worker_baseline_client(int(rest[0]), rest[1], Path(rest[2]))
        else:
            out = worker_inference(rest[0], [Path(p) for p in rest[1:]])
        print(json.dumps(out))
        return

    import platform

    globals()["DATASET"] = args.dataset
    os.environ["IOMT_BENCHMARK_DATASET"] = DATASET
    results = run_benchmark()
    payload = {
        "description": __doc__.strip().splitlines()[0],
        "dataset": DATASET,
        "task": TASK,
        "num_clients": NUM_CLIENTS,
        "cpu_limit": "1 core (sched_setaffinity), single-threaded BLAS/OpenMP",
        "memory_budget_mb": EDGE_MEMORY_BUDGET_MB,
        "host": {"platform": platform.platform(), "python": platform.python_version(), "cpus_visible": os.cpu_count()},
        "methods": results,
    }
    out_dir = PROJECT_ROOT / "results"
    file_name = "federated_efficiency" if DATASET == "wustl_ehms" else f"federated_efficiency_{DATASET}"
    (out_dir / f"{file_name}.json").write_text(json.dumps(payload, indent=2))
    cols = [
        "client_train_memory_overhead_mb_mean",
        "client_peak_rss_mb_max",
        "client_compute_sec_mean",
        "client_uploaded_kb_mean",
        "global_model_size_kb",
        "model_load_ram_mb",
        "latency_1_record_p50_ms",
        "latency_500_records_p50_ms",
        "attack_f1",
        "roc_auc",
        "fits_512mb_edge_budget",
    ]
    with open(out_dir / f"{file_name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", *cols])
        for m, r in results.items():
            w.writerow([m, *[r[c] for c in cols]])
    print(f"[bench] wrote {out_dir / file_name}.json")


if __name__ == "__main__":
    main()
