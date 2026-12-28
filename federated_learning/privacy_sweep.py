"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Runs the first privacy trial for different epsilon values.
NOW:     In the main method, run_experiments.py runs the main experiments.

Original notes:
Federated SecAgg + Differentially-Private Histogram GBDT Privacy-Utility Sweep (Step 3).

Evaluates `FedDPHistogramStrategy` + `DPHistogramFlowerClient` with X25519 SecAgg
and Opacus `RDPAccountant` (`delta = 1e-5`) across epsilon in {1, 5, 10, inf}
over 5 seeds (42..46) on WUSTL-EHMS-2020 (IID and Non-IID Dirichlet alpha=0.5).

Clearly reports:
- Accuracy, Precision, Recall, Attack F1, ROC-AUC, PR-AUC (mean +/- std over 5 seeds)
- Exact Opacus RDP achieved epsilon & calibrated noise multiplier
- Utility cost relative to FedDPHistogram(epsilon=inf) and non-private FedSoftVotingStrategy
- Exports trained LightGBM-compatible boosters to `models/privacy_dp/`
Outputs `results/metrics/privacy_sweep.json` and `results/metrics/privacy_sweep.csv`.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.dp_histogram_gbdt import DEFAULT_DELTA, run_dp_federated_gbdt
from federated_learning.splits import partition_dirichlet_non_iid, partition_iid_stratified

SEEDS = (42, 43, 44, 45, 46)
EPSILON_GRID: Tuple[Optional[float], ...] = (1.0, 5.0, 10.0, None)  # None -> inf


def _load_canonical_wustl(project_root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    train_df = pd.read_csv(project_root / "dataset" / "processed" / "train.csv")
    test_df = pd.read_csv(project_root / "dataset" / "processed" / "test.csv")
    with open(project_root / "dataset" / "processed" / "feature_names.json", "r", encoding="utf-8") as f:
        fcols = list(json.load(f)["features"])

    X_train = train_df[fcols].to_numpy(dtype=np.float64)
    y_train_bin = train_df["Label"].to_numpy(dtype=np.int32)
    y_train_multi = train_df["Attack_Category_Code"].to_numpy(dtype=np.int32)
    X_test = test_df[fcols].to_numpy(dtype=np.float64)
    y_test = test_df["Label"].to_numpy(dtype=np.int32)
    return X_train, y_train_bin, y_train_multi, X_test, y_test, fcols


def _summarize_stats(vals: List[float]) -> Dict[str, Any]:
    return {
        "mean": float(statistics.mean(vals)),
        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        "values": [float(v) for v in vals],
    }


def _evaluate_run(
    client_parts: List[Tuple[np.ndarray, np.ndarray]],
    fcols: List[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    eps: Optional[float],
    seed: int,
    export_txt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    ens, meta = run_dp_federated_gbdt(
        client_partitions=client_parts,
        feature_names=fcols,
        target_epsilon=eps,
        delta=DEFAULT_DELTA,
        seed=seed,
        n_trees=30,
        max_depth=3,
        features_per_level=4,
        sample_rate=0.35,
        learning_rate=0.18,
        neg_weight=0.35,
        pos_weight=1.0,
        clip_norm=1.0,
        n_bins=20,
    )
    y_prob = np.asarray(ens.predict_proba(X_test), dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int32)

    lgb_txt = ens.export_to_lightgbm_text()
    if export_txt_path is not None:
        export_txt_path.parent.mkdir(parents=True, exist_ok=True)
        export_txt_path.write_text(lgb_txt, encoding="utf-8")

    booster = lgb.Booster(model_str=lgb_txt)
    lgb_prob = np.asarray(booster.predict(X_test), dtype=np.float64)
    lgb_export_max_diff = float(np.max(np.abs(lgb_prob - y_prob)))

    return {
        "seed": int(seed),
        "achieved_epsilon": meta["achieved_epsilon"],
        "noise_multiplier": float(meta["noise_multiplier"]),
        "sigma_total": float(meta["sigma_total"]),
        "communication_kb": float(meta["communication_kb"]),
        "training_time_sec": float(meta["training_time_sec"]),
        "lgb_export_max_abs_diff": lgb_export_max_diff,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "attack_f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
    }


def run_privacy_sweep(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Runs complete 5-seed privacy-utility sweep on WUSTL IID & Non-IID Dirichlet(alpha=0.5)."""
    X_tr, y_tr_bin, y_tr_multi, X_te, y_te, fcols = _load_canonical_wustl(project_root)

    # Load existing non-private baselines for honest side-by-side comparison
    fed_eval_path = project_root / "results" / "metrics" / "federated_evaluation.json"
    fed_eval = json.loads(fed_eval_path.read_text(encoding="utf-8"))
    soft_voting_iid = fed_eval["comparison"]["Federated_IID_Ensemble"]
    soft_voting_non_iid = fed_eval["comparison"]["Federated_Non_IID_Ensemble"]

    stage1b_path = project_root / "results" / "metrics" / "stage1b_feasibility_results.json"
    stage1b_ref: Optional[Dict[str, Any]] = None
    if stage1b_path.exists():
        s1b = json.loads(stage1b_path.read_text(encoding="utf-8"))
        st = s1b.get("statistical_summary", {})
        stage1b_ref = {
            "method": "Deprecated Post-Hoc Leaf Noise (Phase 5 Stage 1b, nominal eps=50)",
            "accuracy_mean": st.get("accuracy", {}).get("mean"),
            "attack_f1_mean": st.get("attack_f1", {}).get("mean"),
            "roc_auc_mean": st.get("roc_auc", {}).get("mean"),
            "note": s1b.get("scientific_disclaimer"),
        }

    partition_defs = {
        "federated_iid": {
            "label": "Federated IID (3 Clients)",
            "indices_list": partition_iid_stratified(y_tr_multi, num_clients=3, random_state=42),
            "non_private_soft_voting": {
                "label": "Non-Private FedSoftVoting Baseline (Phase 4 IID, server_round=1)",
                "epsilon": "inf (no DP, no SecAgg)",
                "accuracy": float(soft_voting_iid["accuracy"]),
                "attack_f1": float(soft_voting_iid["f1_score"]),
                "roc_auc": float(soft_voting_iid["roc_auc"]),
                "pr_auc": soft_voting_iid.get("pr_auc"),
                "communication_kb": float(soft_voting_iid["communication_kb"]),
            },
        },
        "federated_non_iid": {
            "label": "Federated Non-IID Dirichlet alpha=0.5 (3 Clients)",
            "indices_list": partition_dirichlet_non_iid(
                y_tr_multi, y_tr_bin, num_clients=3, alpha=0.5, random_state=42
            ),
            "non_private_soft_voting": {
                "label": "Non-Private FedSoftVoting Baseline (Phase 4 Non-IID, server_round=1)",
                "epsilon": "inf (no DP, no SecAgg)",
                "accuracy": float(soft_voting_non_iid["accuracy"]),
                "attack_f1": float(soft_voting_non_iid["f1_score"]),
                "roc_auc": float(soft_voting_non_iid["roc_auc"]),
                "pr_auc": soft_voting_non_iid.get("pr_auc"),
                "communication_kb": float(soft_voting_non_iid["communication_kb"]),
            },
        },
    }

    dp_models_dir = project_root / "models" / "privacy_dp"
    dp_models_dir.mkdir(parents=True, exist_ok=True)

    sweep_results: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for part_key, pcfg in partition_defs.items():
        idxs_list = pcfg["indices_list"]
        client_parts = [(X_tr[idx], y_tr_bin[idx]) for idx in idxs_list]
        non_priv_ref = pcfg["non_private_soft_voting"]

        print(f"\n[PrivacySweep] Running {pcfg['label']} across epsilon in {{1, 5, 10, inf}} x {len(SEEDS)} seeds...")
        entries: List[Dict[str, Any]] = []
        inf_summary: Optional[Dict[str, Any]] = None

        # Evaluate inf first or compute utility cost after collecting all settings
        raw_settings: List[Dict[str, Any]] = []
        for eps in EPSILON_GRID:
            eps_label = "inf" if eps is None else str(int(eps) if float(eps).is_integer() else eps)
            trials: List[Dict[str, Any]] = []
            for seed in SEEDS:
                export_path = (
                    dp_models_dir / part_key / f"dp_hist_eps{eps_label}_seed{seed}.txt"
                    if seed == SEEDS[0]
                    else None
                )
                trial = _evaluate_run(
                    client_parts=client_parts,
                    fcols=fcols,
                    X_test=X_te,
                    y_test=y_te,
                    eps=eps,
                    seed=seed,
                    export_txt_path=export_path,
                )
                trials.append(trial)

            summary = {
                "epsilon_label": eps_label,
                "target_epsilon": "inf" if eps is None else float(eps),
                "achieved_epsilon": trials[0]["achieved_epsilon"],
                "delta": float(DEFAULT_DELTA) if eps is not None else None,
                "noise_multiplier": float(trials[0]["noise_multiplier"]),
                "sigma_total": float(trials[0]["sigma_total"]),
                "communication_kb": float(trials[0]["communication_kb"]),
                "num_seeds": len(SEEDS),
                "seeds": list(SEEDS),
                "max_lgb_export_diff": float(max(t["lgb_export_max_abs_diff"] for t in trials)),
                "metrics": {
                    k: _summarize_stats([t[k] for t in trials])
                    for k in ("accuracy", "precision", "recall", "attack_f1", "roc_auc", "pr_auc", "training_time_sec")
                },
                "per_seed_trials": trials,
            }
            if eps is None:
                inf_summary = summary
            raw_settings.append(summary)

        assert inf_summary is not None
        for entry in raw_settings:
            m = entry["metrics"]
            im = inf_summary["metrics"]
            # Utility cost = (Non-private reference - DP setting) in metric points (positive = drop)
            entry["utility_cost_vs_dp_inf"] = {
                "accuracy_drop": float(im["accuracy"]["mean"] - m["accuracy"]["mean"]),
                "attack_f1_drop": float(im["attack_f1"]["mean"] - m["attack_f1"]["mean"]),
                "roc_auc_drop": float(im["roc_auc"]["mean"] - m["roc_auc"]["mean"]),
            }
            entry["utility_cost_vs_soft_voting_non_private"] = {
                "accuracy_drop": float(non_priv_ref["accuracy"] - m["accuracy"]["mean"]),
                "attack_f1_drop": float(non_priv_ref["attack_f1"] - m["attack_f1"]["mean"]),
                "roc_auc_drop": float(non_priv_ref["roc_auc"] - m["roc_auc"]["mean"]),
            }
            entries.append(entry)

            print(
                f"  eps={entry['epsilon_label']:>3} (nm={entry['noise_multiplier']:5.2f}): "
                f"ACC={m['accuracy']['mean']*100:.2f}%+/-{m['accuracy']['std']*100:.2f}% | "
                f"F1={m['attack_f1']['mean']*100:.2f}%+/-{m['attack_f1']['std']*100:.2f}% | "
                f"AUC={m['roc_auc']['mean']:.4f}+/-{m['roc_auc']['std']:.4f} | "
                f"dF1_vs_inf={entry['utility_cost_vs_dp_inf']['attack_f1_drop']*100:+.2f}pp"
            )
            csv_rows.append(
                {
                    "partition": part_key,
                    "target_epsilon": entry["epsilon_label"],
                    "achieved_epsilon": entry["achieved_epsilon"],
                    "delta": entry["delta"] if entry["delta"] is not None else "N/A",
                    "noise_multiplier": round(entry["noise_multiplier"], 6),
                    "accuracy_mean": round(m["accuracy"]["mean"], 6),
                    "accuracy_std": round(m["accuracy"]["std"], 6),
                    "attack_f1_mean": round(m["attack_f1"]["mean"], 6),
                    "attack_f1_std": round(m["attack_f1"]["std"], 6),
                    "roc_auc_mean": round(m["roc_auc"]["mean"], 6),
                    "roc_auc_std": round(m["roc_auc"]["std"], 6),
                    "pr_auc_mean": round(m["pr_auc"]["mean"], 6),
                    "pr_auc_std": round(m["pr_auc"]["std"], 6),
                    "f1_drop_vs_hist_inf": round(entry["utility_cost_vs_dp_inf"]["attack_f1_drop"], 6),
                    "f1_drop_vs_soft_voting": round(
                        entry["utility_cost_vs_soft_voting_non_private"]["attack_f1_drop"], 6
                    ),
                    "communication_kb": entry["communication_kb"],
                }
            )

        sweep_results[part_key] = {
            "label": pcfg["label"],
            "non_private_soft_voting_baseline": non_priv_ref,
            "epsilon_sweep": entries,
        }

    report = {
        "benchmark_name": "FedDPHistogramStrategy + X25519 SecAgg + Opacus RDP Privacy-Utility Sweep",
        "dataset": "WUSTL-EHMS-2020",
        "privacy_mechanism": {
            "protocol": "Federated Histogram GBDT (`FedDPHistogramStrategy`) + Pairwise X25519 SecAgg + Per-Sample L2 Gradient Clipping + Calibrated Gaussian Mechanism",
            "accountant": "opacus.accountants.RDPAccountant (get_noise_multiplier)",
            "delta": float(DEFAULT_DELTA),
            "epsilon_values": ["1", "5", "10", "inf"],
            "seeds": list(SEEDS),
            "hyperparameters": {
                "n_trees": 30,
                "max_depth": 3,
                "features_per_level": 4,
                "sample_rate_q": 0.35,
                "learning_rate": 0.18,
                "clip_norm_C": 1.0,
                "n_bins": 20,
                "bin_edges_source": "Data-independent multi-scale sinh grid (zero privacy budget)",
            },
            "secagg_guarantee": "Pairwise masks over Z_{2^61-1} cancel upon summation; server observes only masked uint64 shares.",
        },
        "partitions": sweep_results,
        "deprecated_posthoc_comparison": stage1b_ref,
        "limitations_and_gaps_ref": "GAPS.md",
        "honesty_notes": [
            "Non-private FedSoftVoting (Phase 4 IID: 82.08% Attack F1 / 0.9746 ROC-AUC) remains a clearly labeled non-private baseline with neither SecAgg nor DP.",
            "DP Histogram GBDT operates on already-standardized WUSTL features (StandardScaler fit on train.csv without DP) and protects federated histogram rounds against an honest-but-curious non-colluding server (see GAPS.md).",
        ],
    }

    out_dir = project_root / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "privacy_sweep.json"
    csv_path = out_dir / "privacy_sweep.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if csv_rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    print(f"\n[PrivacySweep] Saved JSON: {json_path}")
    print(f"[PrivacySweep] Saved CSV:  {csv_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SecAgg + DP Histogram GBDT privacy sweep.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    args = parser.parse_args()
    run_privacy_sweep(project_root=Path(args.project_root))


if __name__ == "__main__":
    main()
