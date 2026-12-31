"""
PURPOSE: The main WUSTL test. Whole attack bursts are either in training or in the test.
WHY:     Records of one attack burst look almost equal. A split record by record puts one
         burst in both parts, so the score looks better than it really is. Here the model is
         tested only on bursts that it has never seen. These are the WUSTL scores we report.
HOW:     1. divide the bursts (Block_ID) into 5 parts (folds)
         2. train on 4 parts and test on the fifth, 5 times, so every record is tested once
         3. repeat each of these with new privacy noise, 3 times
         4. save every run and the average in results/metrics/fedlgbm/grouped_split.json
         A run that is already saved is skipped, so a stopped test can be continued.

It uses the same gateway and tree code as the Flower app, but calls the 3 gateways directly.
SecAgg+ is left out, because it only hides the numbers and does not change their sum.

RUN:     python federated_learning/grouped_evaluation.py       (about 5 minutes on 4 cores)

VIVA: Why do you report an average and not your best run?
      The privacy noise is random, so one run can be lucky or unlucky. An average is fair.
VIVA: Why are the ECU-IoHT and CICIoMT2024 datasets not tested here?
      Their normal test is already strict: ECU-IoHT is split by time, CICIoMT2024 by recording.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.fedlgbm import (  # noqa: E402
    ClientTrainer,
    FedLGBMModel,
    TrainingConfig,
    TreeGrower,
    build_fine_grid,
    calibrate_noise,
)
from federated_learning.run_experiments import EPSILONS, default_config, eps_label  # noqa: E402
from federated_learning.scores import binary_scores, multiclass_scores  # noqa: E402

OUT = PROJECT_ROOT / "results" / "metrics" / "fedlgbm" / "grouped_split.json"
N_FOLDS = 5
NUM_CLIENTS = 3
DP_REPEATS = 3  # only for runs with privacy noise; without noise there is nothing random to repeat
CENTRALIZED = "centralized"  # a normal LightGBM on all records in one place, for comparison

# One run: task, partition, epsilon label (or CENTRALIZED), fold, repeat
RunId = Tuple[str, str, str, int, int]


@lru_cache(maxsize=1)
def load_folds() -> Tuple[Any, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """PURPOSE: Reads WUSTL and gives the row numbers of training and test for each fold."""
    from sklearn.model_selection import StratifiedGroupKFold

    from data.loaders import fit_transform_split, load_dataset

    bundle = load_dataset("wustl_ehms", project_root=PROJECT_ROOT)
    # Only the public Flgs codes are changed to numbers here. Nothing is scaled.
    X, _, _ = fit_transform_split(bundle.X, [bundle.X], bundle.features, bundle.categorical_features, scale_numeric=False)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = splitter.split(X, bundle.binary_labels, bundle.groups)
    return bundle, X.to_numpy(dtype=np.float32), list(folds)


def divide_between_gateways(bundle: Any, rows: np.ndarray, partition: str, seed: int) -> List[np.ndarray]:
    """PURPOSE: One part of the training rows per gateway: same mix (iid) or different mix (non_iid)."""
    if partition == "iid":
        return np.array_split(np.random.default_rng(seed).permutation(len(rows)), NUM_CLIENTS)
    from federated_learning.splits import partition_dirichlet_non_iid

    return partition_dirichlet_non_iid(
        bundle.multiclass_labels[rows], bundle.binary_labels[rows], num_clients=NUM_CLIENTS, random_state=seed
    )


def train_in_process(
    X: np.ndarray, y: np.ndarray, parts: List[np.ndarray], features: List[str], num_class: int, cfg: TrainingConfig
) -> FedLGBMModel:
    """
    PURPOSE: The federated training of flower_app.py without Flower.
    INPUT:   parts - the row numbers of each gateway, num_class - 1 for Normal or Attack
    """
    gateways = [ClientTrainer(X[rows], y[rows], num_class=num_class) for rows in parts]
    server = TreeGrower(features, num_class, cfg)
    noise = calibrate_noise(cfg, len(features))
    # Every gateway adds only its share. Together the shares give the full noise.
    bin_noise, tree_noise = (noise[name] / math.sqrt(NUM_CLIENTS) for name in ("sigma_bins", "sigma_tree"))

    # Round 1: the borders of the bins
    fine_grid = build_fine_grid()
    counts = np.sum([gateway.fine_grid_counts(fine_grid, bin_noise) for gateway in gateways], axis=0)
    server.set_bin_edges_from_counts(counts, fine_grid, 3.0 * noise["sigma_bins"])
    for gateway in gateways:
        gateway.set_bin_edges(server.bin_edges, server.n_bins)
        gateway.set_class_weights(server.class_weights)

    # Every later round: one level of one tree
    for server_round in range(2, server.num_rounds + 1):
        iteration, depth = server.step_of_round(server_round)
        chosen_features = server.begin_level(iteration, depth)
        model_text = server.model.to_lightgbm_text()
        tables = []
        for gateway in gateways:
            gateway.sync_global_model(model_text, server.model.num_iterations, server.model.init_score)
            tables.append(
                gateway.level_histogram(server.growing, depth, chosen_features, cfg.sample_rate, cfg.clip_norm, tree_noise)
            )
        server.apply_level(depth, chosen_features, np.sum(tables, axis=0))
    return server.model


def train_centralized(X: np.ndarray, y: np.ndarray, features: List[str]) -> Any:
    """PURPOSE: The comparison model: the same normal LightGBM as in multi_dataset.py."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from federated_learning.multi_dataset import _train_centralized_booster

    train, val = train_test_split(np.arange(len(X)), test_size=0.20, stratify=y, random_state=42)
    tables = [pd.DataFrame(X[rows], columns=features) for rows in (train, val)]
    booster, _, _ = _train_centralized_booster(
        tables[0], y[train], tables[1], y[val], features, "binary", 2, n_estimators=300, random_state=42
    )
    return booster


def run_one(run: RunId) -> Dict[str, Any]:
    """PURPOSE: Trains and tests one model. OUTPUT: its scores, ready to be saved."""
    task, partition, epsilon, fold, repeat = run
    bundle, X, folds = load_folds()
    train, test = folds[fold]
    features = list(bundle.features)
    y = np.asarray(bundle.binary_labels if task == "binary" else bundle.multiclass_labels)

    if epsilon == CENTRALIZED:
        probability = np.asarray(train_centralized(X[train], y[train], features).predict(X[test]))
    else:
        cfg = default_config(float(epsilon))
        parts = divide_between_gateways(bundle, train, partition, seed=42 + repeat)
        num_class = 1 if task == "binary" else len(bundle.multiclass_names)
        probability = train_in_process(X[train], y[train], parts, features, num_class, cfg).predict_proba(X[test])

    result = {
        "task": task, "partition": partition, "epsilon": epsilon, "fold": fold, "repeat": repeat,
        "test_rows": int(len(test)),
    }
    if task == "multiclass":
        scores = multiclass_scores(y[test], probability, dict(bundle.multiclass_names), 0.0)
        return {**result, "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]}

    scores = binary_scores(y[test], probability, 0.0)
    names = np.asarray(bundle.original_labels)[test].astype(str)
    is_attack = y[test] == 1
    return {
        **result,
        **{name: scores[name] for name in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "fpr")},
        "confusion_matrix": scores["confusion_matrix"],
        "per_attack": {
            name: {
                "support": int((names == name).sum()),
                "detection_rate": float(np.mean(probability[names == name] >= 0.5)),
            }
            for name in np.unique(names[is_attack])
        },
    }


def all_runs() -> List[RunId]:
    """PURPOSE: The list of everything that must be trained."""
    runs: List[RunId] = []
    for fold in range(N_FOLDS):
        runs.append(("binary", "all_records", CENTRALIZED, fold, 0))
        for task in ("binary", "multiclass"):
            for partition in ("iid", "non_iid"):
                for eps in EPSILONS:
                    repeats = DP_REPEATS if math.isfinite(eps) else 1
                    runs += [(task, partition, eps_label(eps), fold, repeat) for repeat in range(repeats)]
    return runs


def average(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    PURPOSE: The average of all runs with the same settings, plus the lowest and highest run.
    HOW:     Scores are averaged over the runs. Record counts are added over the 5 folds (every
             record is tested once) and averaged over the repeats.
    """
    main_score = "f1_score" if "f1_score" in runs[0] else "macro_f1"
    values = [run[main_score] for run in runs]
    out: Dict[str, Any] = {
        "runs": len(runs),
        "lowest": min(values),
        "highest": max(values),
        "std": float(np.std(values, ddof=1)),
    }
    for name in ("accuracy", "precision", "recall", "f1_score", "macro_f1", "roc_auc", "fpr"):
        if name in runs[0]:
            out[name] = float(np.mean([run[name] for run in runs]))
    if main_score == "macro_f1":
        return out

    repeats = len(runs) // N_FOLDS
    out["confusion_matrix"] = {
        name: round(sum(run["confusion_matrix"][name] for run in runs) / repeats) for name in runs[0]["confusion_matrix"]
    }
    out["per_attack"] = {}
    for name in runs[0]["per_attack"]:
        parts = [run["per_attack"][name] for run in runs]
        records = sum(part["support"] for part in parts)
        found = sum(part["support"] * part["detection_rate"] for part in parts)
        out["per_attack"][name] = {"support": round(records / repeats), "detection_rate": found / records}
    return out


def summarize(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """PURPOSE: One average per setting, as summary[task][partition][epsilon]."""
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for run in runs:
        groups.setdefault((run["task"], run["partition"], run["epsilon"]), []).append(run)
    summary: Dict[str, Any] = {}
    for (task, partition, epsilon), group in groups.items():
        summary.setdefault(task, {}).setdefault(partition, {})[epsilon] = average(group)
    return summary


def run_id(run: Dict[str, Any]) -> RunId:
    return run["task"], run["partition"], run["epsilon"], run["fold"], run["repeat"]


def main() -> None:
    parser = argparse.ArgumentParser(description="WUSTL test with whole attack bursts kept apart.")
    parser.add_argument("--force", action="store_true", help="train again, also the runs that are already saved")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    saved: Dict[RunId, Dict[str, Any]] = {}
    if OUT.exists() and not args.force:
        saved = {run_id(run): run for run in json.loads(OUT.read_text())["runs"]}
    wanted = all_runs()
    missing = [run for run in wanted if run not in saved]
    print(f"{len(wanted) - len(missing)} runs are saved, {len(missing)} runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_one, missing):
            saved[run_id(result)] = result

    runs = [saved[run] for run in wanted]
    out = {
        "dataset": "wustl_ehms",
        "split": f"{N_FOLDS}-fold StratifiedGroupKFold on Block_ID (whole bursts kept apart)",
        "runner": "same federated LightGBM code, clients called directly (no Flower, no SecAgg+)",
        "summary": summarize(runs),
        "runs": runs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    main_result = out["summary"]["binary"]["iid"]["10"]
    print(f"WUSTL attack F1 at epsilon 10: {main_result['f1_score']:.4f}, average of {main_result['runs']} runs")


if __name__ == "__main__":
    main()
