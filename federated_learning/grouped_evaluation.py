"""
PURPOSE: The harder WUSTL test. Whole attack bursts are either in training or in the test.
WHY:     It shows how well the model finds attack bursts that it has never seen.

Harder WUSTL-EHMS-2020 test: whole attack bursts are kept out of training.

The normal 80/20 split works row by row, so rows from one attack burst land in both the
training and the test part. Here every burst (`Block_ID`) is either fully in training or fully
in testing, in 5 folds. Report these scores next to the row-by-row ones.

It uses the same client, histogram and tree code as the Flower app, but calls the 3 clients
directly instead of starting Flower. SecAgg+ is left out because it does not change the sum.
DP noise is fresh on every run, so epsilon = 10 scores change slightly each time; every fold
is trained 3 times.

Usage: python federated_learning/grouped_evaluation.py
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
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
from federated_learning.run_experiments import default_config, eps_label  # noqa: E402

OUT = PROJECT_ROOT / "results" / "metrics" / "fedlgbm" / "grouped_split.json"
N_FOLDS = 5
NUM_CLIENTS = 3
DP_REPEATS = 3


def train_in_process(X: np.ndarray, y: np.ndarray, features: List[str], cfg: TrainingConfig, seed: int) -> FedLGBMModel:
    parts = np.array_split(np.random.default_rng(seed).permutation(len(X)), NUM_CLIENTS)
    clients = [ClientTrainer(X[p], y[p], num_class=1) for p in parts]
    grower = TreeGrower(features, 1, cfg)
    noise = calibrate_noise(cfg, len(features))
    s_bins, s_tree = (noise[k] / math.sqrt(NUM_CLIENTS) for k in ("sigma_bins", "sigma_tree"))
    fine = build_fine_grid()
    counts = np.sum([c.fine_grid_counts(fine, s_bins) for c in clients], axis=0)
    grower.set_bin_edges_from_counts(counts, fine, 3.0 * noise["sigma_bins"])
    for c in clients:
        c.set_bin_edges(grower.bin_edges, grower.n_bins)
    for rnd in range(2, grower.num_rounds + 1):
        it, depth = grower.step_of_round(rnd)
        fs = grower.begin_level(it, depth)
        text = grower.model.to_lightgbm_text()
        hists = []
        for c in clients:
            c.sync_global_model(text, grower.model.num_iterations, grower.model.init_score)
            hists.append(c.level_histogram(grower.growing, depth, fs, cfg.sample_rate, cfg.clip_norm, s_tree))
        grower.apply_level(depth, fs, np.sum(hists, axis=0))
    return grower.model


def load_folds() -> Tuple[Any, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    from sklearn.model_selection import StratifiedGroupKFold

    from data.loaders import fit_transform_split, load_dataset

    bundle = load_dataset("wustl_ehms", project_root=PROJECT_ROOT)
    # Only the public Flgs codes are mapped to integers here; nothing is scaled.
    X, _, _ = fit_transform_split(bundle.X, [bundle.X], bundle.features, bundle.categorical_features, scale_numeric=False)
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42).split(X, bundle.binary_labels, bundle.groups)
    return bundle, X.to_numpy(dtype=np.float32), list(folds)


def _run(job: Tuple[int, float, int]) -> Dict[str, Any]:
    import contextlib
    import io

    from sklearn.metrics import f1_score, roc_auc_score

    fold, eps, repeat = job
    with contextlib.redirect_stdout(io.StringIO()):
        bundle, X, folds = load_folds()
    tr, te = folds[fold]
    y, fam = bundle.binary_labels, bundle.multiclass_labels[te]
    model = train_in_process(X[tr], y[tr], list(bundle.features), default_config(eps), seed=42 + repeat)
    prob = model.predict_proba(X[te])
    flagged = prob >= 0.5
    return {
        "epsilon": eps_label(eps),
        "fold": fold,
        "repeat": repeat,
        "test_rows": int(len(te)),
        "test_attacks": int(y[te].sum()),
        "attack_f1": float(f1_score(y[te], flagged, zero_division=0)),
        "roc_auc": float(roc_auc_score(y[te], prob)),
        "false_alarm_rate": float(flagged[fam == 0].mean()),
        "spoofing_detection": float(flagged[fam == 1].mean()) if (fam == 1).any() else None,
        "data_alteration_detection": float(flagged[fam == 2].mean()) if (fam == 2).any() else None,
    }


def main() -> None:
    jobs = [(f, 10.0, r) for f in range(N_FOLDS) for r in range(DP_REPEATS)] + [(f, math.inf, 0) for f in range(N_FOLDS)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(_run, jobs))
    summary = {}
    for eps in ("10", "inf"):
        rs = [r for r in runs if r["epsilon"] == eps]
        folds = [float(np.mean([r["attack_f1"] for r in rs if r["fold"] == f])) for f in range(N_FOLDS)]
        summary[eps] = {
            "attack_f1_mean": float(np.mean(folds)),
            "attack_f1_min_fold": min(folds),
            "attack_f1_max_fold": max(folds),
            "roc_auc_mean": float(np.mean([r["roc_auc"] for r in rs])),
            "false_alarm_rate_mean": float(np.mean([r["false_alarm_rate"] for r in rs])),
            **{
                f"{k}_mean": float(np.mean([r[k] for r in rs if r[k] is not None]))
                for k in ("spoofing_detection", "data_alteration_detection")
            },
        }
    out = {
        "dataset": "wustl_ehms",
        "task": "binary",
        "split": f"{N_FOLDS}-fold StratifiedGroupKFold on Block_ID (whole bursts kept apart)",
        "runner": "same federated LightGBM code, clients called directly (no Flower, no SecAgg+)",
        "summary": summary,
        "runs": runs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
