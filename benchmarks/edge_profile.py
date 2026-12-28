"""
PURPOSE: Measures speed and memory of the saved models on a small computer (1 CPU core, 512 MB).
WHY:     A hospital gateway is much weaker than our laptop.

Edge-Constrained Resource Profiler for Final IoMT Models .

Measures model artifact size (KB), model-only memory (load RSS delta + inference tracemalloc
peak), total peak process RSS against a 512 MB edge memory budget, and single-record /
batch-500 inference latency under a 1-CPU-core constraint.

Execution Environment Transparency:
- Inside Linux Docker/cgroups (`docker run --cpus=1 --memory=512m`): detects cgroup limits
  and records `profiling_method = "linux_cgroup_container"`.
- On hosts without Docker (e.g., Windows): pins worker process CPU affinity to 1 logical core
  (`psutil.Process.cpu_affinity([0])`) with single-thread OpenMP/BLAS env vars and enforces an
  explicit `psutil` 512 MB RSS budget check (`profiling_method = "single_core_cpu_affinity_psutil_fallback"`).

Outputs:
- results/edge_profile.json
- results/edge_profile.csv
"""

import argparse
import csv
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMORY_BUDGET_MB = 512.0
N_SINGLE_RUNS = 400
N_BATCH500_RUNS = 40
BATCH_SIZE = 500


def _detect_cgroup_limits() -> Dict[str, Any]:
    """Detects Linux cgroup v2/v1 CPU and memory limits if running inside a container."""
    in_docker = Path("/.dockerenv").exists()
    mem_limit_mb = None
    for path_str in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        p = Path(path_str)
        if p.exists():
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    val = int(raw)
                    if val < (1 << 50):
                        mem_limit_mb = round(val / (1024.0 * 1024.0), 2)
                        break
            except OSError:
                pass
    return {
        "in_docker": in_docker,
        "cgroup_memory_limit_mb": mem_limit_mb,
    }


def _profile_target_worker(target_id: str, project_root: Path) -> Dict[str, Any]:
    """Isolated single-core worker measuring one model's disk size, RAM, and latency."""
    proc = psutil.Process(os.getpid())
    affinity_applied = False
    pinned_cores: List[int] = []
    try:
        avail = proc.cpu_affinity()
        if avail:
            proc.cpu_affinity([avail[0]])
            pinned_cores = [int(avail[0])]
            affinity_applied = True
    except (AttributeError, NotImplementedError, OSError):
        affinity_applied = False

    # Pre-load test batch and ML libraries before measuring model-only load RSS delta
    with open(project_root / "dataset" / "processed" / "feature_names.json", "r", encoding="utf-8") as f:
        feature_cols = list(json.load(f)["features"])
    test_df = pd.read_csv(project_root / "dataset" / "processed" / "test.csv")
    X_batch = np.array(
        test_df[feature_cols].iloc[:BATCH_SIZE].to_numpy(dtype=np.float64, copy=True),
        copy=True,
    )
    del test_df
    _ = (lgb.Booster, lgb.LGBMClassifier, joblib.load)
    gc.collect()

    rss_before_load = int(proc.memory_info().rss)
    t_load0 = time.perf_counter()

    if target_id == "centralized_baseline":
        art_paths = [project_root / "models" / "baseline" / "lightgbm_baseline.joblib"]
        artifact = joblib.load(art_paths[0])
        model = artifact["model"]
        model.set_params(n_jobs=1)

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)

        display_name = "Centralized LightGBM Baseline (Phase 3)"
        privacy_tag = "Non-Private"

    elif target_id == "federated_iid":
        fed_dir = project_root / "models" / "federated" / "iid"
        meta_path = fed_dir / "ensemble_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        weights = {int(k): float(v) for k, v in meta["client_weights"].items()}
        tot = sum(weights.values())
        weights = {k: v / tot for k, v in weights.items()}
        art_paths = [fed_dir / f"client_{cid}_booster.txt" for cid in (0, 1, 2)] + [meta_path]
        boosters = {cid: lgb.Booster(model_file=str(fed_dir / f"client_{cid}_booster.txt")) for cid in (0, 1, 2)}

        def predict_fn(X: np.ndarray) -> np.ndarray:
            out = np.zeros(len(X), dtype=np.float64)
            for cid, b in boosters.items():
                out += weights[cid] * np.asarray(b.predict(X, num_threads=1), dtype=np.float64)
            return out

        display_name = "Flower Soft-Voting IID Ensemble (3 Clients, Phase 4)"
        privacy_tag = "Non-Private Baseline"

    elif target_id == "dp_hist_eps5_iid":
        dp_path = project_root / "models" / "privacy_dp" / "federated_iid" / "dp_hist_eps5_seed42.txt"
        art_paths = [dp_path]
        booster = lgb.Booster(model_file=str(dp_path))

        def predict_fn(X: np.ndarray) -> np.ndarray:
            return np.asarray(booster.predict(X, num_threads=1), dtype=np.float64)

        display_name = "SecAgg + DP Histogram GBDT (epsilon=5.0, LightGBM Export)"
        privacy_tag = "SecAgg + (5.0, 1e-5)-DP"

    else:
        raise ValueError(f"Unknown edge profile target_id: {target_id}")

    load_time_ms = (time.perf_counter() - t_load0) * 1000.0
    gc.collect()
    rss_after_load = int(proc.memory_info().rss)
    model_load_rss_delta_mb = float(max(0, rss_after_load - rss_before_load) / (1024.0 * 1024.0))
    model_size_kb = float(sum(p.stat().st_size for p in art_paths) / 1024.0)

    # Warmup
    for i in range(25):
        _ = predict_fn(X_batch[i : i + 1])
    for _ in range(5):
        _ = predict_fn(X_batch)

    # Measure inference tracemalloc peak & latencies under 1-core affinity
    peak_rss = int(proc.memory_info().rss)
    tracemalloc.start()
    single_ms: List[float] = []
    batch_ms: List[float] = []
    try:
        for i in range(N_SINGLE_RUNS):
            row = X_batch[i % BATCH_SIZE : (i % BATCH_SIZE) + 1]
            t0 = time.perf_counter()
            _ = predict_fn(row)
            single_ms.append((time.perf_counter() - t0) * 1000.0)
            if i % 50 == 0:
                peak_rss = max(peak_rss, int(proc.memory_info().rss))

        for _ in range(N_BATCH500_RUNS):
            t0 = time.perf_counter()
            _ = predict_fn(X_batch)
            batch_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, int(proc.memory_info().rss))

        _, infer_tm_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_rss_mb = float(peak_rss / (1024.0 * 1024.0))
    infer_tm_mb = float(infer_tm_peak / (1024.0 * 1024.0))
    model_only_mb = float(model_load_rss_delta_mb + infer_tm_mb)
    b500_p50 = float(np.percentile(batch_ms, 50))
    throughput_rps = float((BATCH_SIZE / b500_p50) * 1000.0) if b500_p50 > 0 else 0.0

    return {
        "model_id": target_id,
        "display_name": display_name,
        "privacy_tag": privacy_tag,
        "artifact_paths": [str(p.relative_to(project_root)).replace("\\", "/") for p in art_paths],
        "model_size_kb": round(model_size_kb, 3),
        "load_time_ms": round(load_time_ms, 3),
        "model_only_memory_mb": round(model_only_mb, 4),
        "model_load_rss_delta_mb": round(model_load_rss_delta_mb, 4),
        "inference_tracemalloc_peak_mb": round(infer_tm_mb, 4),
        "peak_rss_mb": round(peak_rss_mb, 3),
        "memory_budget_mb": MEMORY_BUDGET_MB,
        "within_512mb_budget": bool(peak_rss_mb <= MEMORY_BUDGET_MB),
        "budget_headroom_mb": round(MEMORY_BUDGET_MB - peak_rss_mb, 3),
        "single_record_p50_ms": round(float(np.percentile(single_ms, 50)), 4),
        "single_record_p95_ms": round(float(np.percentile(single_ms, 95)), 4),
        "single_record_p99_ms": round(float(np.percentile(single_ms, 99)), 4),
        "batch500_p50_ms": round(b500_p50, 4),
        "batch500_p95_ms": round(float(np.percentile(batch_ms, 95)), 4),
        "throughput_records_per_sec": round(throughput_rps, 1),
        "cpu_affinity_applied": affinity_applied,
        "pinned_cpu_cores": pinned_cores,
    }


def run_edge_profile(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Profiles all final models in isolated single-core subprocesses and writes JSON + CSV."""
    script_path = Path(__file__).resolve()
    cgroup_info = _detect_cgroup_limits()
    profiling_method = (
        "linux_cgroup_container"
        if cgroup_info["in_docker"]
        else "single_core_cpu_affinity_psutil_fallback"
    )

    targets = ("centralized_baseline", "federated_iid", "dp_hist_eps5_iid")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    profiles: List[Dict[str, Any]] = []
    for tid in targets:
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--worker",
                "--target",
                tid,
                "--project-root",
                str(project_root),
            ],
            cwd=str(project_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("EDGE_RESULT:")][-1]
        entry = json.loads(line.split("EDGE_RESULT:", 1)[1])
        profiles.append(entry)
        print(
            f"[EdgeProfile] {tid:22s} | size={entry['model_size_kb']:7.1f} KB | "
            f"model_mem={entry['model_only_memory_mb']:.2f} MB | peak_RSS={entry['peak_rss_mb']:.1f}/512 MB | "
            f"1rec_p50={entry['single_record_p50_ms']:.3f} ms | b500_p50={entry['batch500_p50_ms']:.2f} ms | "
            f"tput={entry['throughput_records_per_sec']:.0f} rec/s"
        )

    report = {
        "benchmark_name": "Constrained Edge Device Resource Profile (1 CPU Core / 512 MB Budget)",
        "dataset": "WUSTL-EHMS-2020",
        "execution_environment": {
            "profiling_method": profiling_method,
            "host_os": platform.platform(),
            "python_version": platform.python_version(),
            "docker_detected": cgroup_info["in_docker"],
            "cgroup_memory_limit_mb": cgroup_info["cgroup_memory_limit_mb"],
            "cpu_constraint": "1 CPU core (process CPU affinity + OMP/BLAS/MKL/LightGBM num_threads=1)",
            "memory_budget_mb": MEMORY_BUDGET_MB,
            "reproducible_docker_command": "docker build -t iomt-edge-profile . && docker run --rm --cpus=1 --memory=512m iomt-edge-profile",
            "honesty_note": (
                "Measured inside Linux cgroup container."
                if cgroup_info["in_docker"]
                else "Docker is not installed on this Windows host; measured via single-core OS CPU affinity fallback "
                "(psutil.Process.cpu_affinity([0]) + num_threads=1) with explicit 512 MB RSS budget verification. "
                "A reproducible Linux Dockerfile is included for --cpus=1 --memory=512m execution."
            ),
        },
        "models": profiles,
    }

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "edge_profile.json"
    csv_path = results_dir / "edge_profile.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    csv_fields = [
        "model_id",
        "privacy_tag",
        "model_size_kb",
        "load_time_ms",
        "model_only_memory_mb",
        "model_load_rss_delta_mb",
        "inference_tracemalloc_peak_mb",
        "peak_rss_mb",
        "within_512mb_budget",
        "single_record_p50_ms",
        "single_record_p95_ms",
        "batch500_p50_ms",
        "batch500_p95_ms",
        "throughput_records_per_sec",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in profiles:
            writer.writerow({k: row[k] for k in csv_fields})

    print(f"[EdgeProfile] Saved JSON: {json_path}")
    print(f"[EdgeProfile] Saved CSV:  {csv_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge resource profiler under 1-CPU / 512 MB budget.")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--target", type=str)
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    args = parser.parse_args()

    if args.worker:
        if not args.target:
            parser.error("--worker requires --target")
        res = _profile_target_worker(args.target, Path(args.project_root))
        print("EDGE_RESULT:" + json.dumps(res))
        return

    run_edge_profile(Path(args.project_root))


if __name__ == "__main__":
    main()
