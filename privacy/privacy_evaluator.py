"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Part of the first privacy idea (noise on finished trees).
NOW:     In the main method, federated_learning/privacy_noise.py is used.

Original notes:
Privacy-Utility Evaluator for Phase 5.
Handles LightGBM full-tree cloning (num_iteration=-1), in-memory leaf assignment
via set_leaf_output()/get_leaf_output(), non-leaf topology equality assertions,
non-silent-overwrite safeguards, save/reload validation, pre-scaled Phase 4
test evaluation, and Stage 1a execution.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from privacy.clipping import (
    clip_leaf_values,
    extract_leaf_structure,
    verify_non_leaf_topology_equal,
)
from privacy.conditional_accountant import (
    REQUIRED_METRIC_KEYS,
    build_client_record,
    build_ensemble_record,
    compute_dynamic_sensitivity,
    expected_model_artifact,
    expected_output_artifact,
    validate_client_record,
    validate_ensemble_record,
)
from privacy.differential_privacy import (
    generate_crn_base_vector,
    scale_crn_perturbation,
    solve_analytical_gaussian_sigma,
)

IN_MEMORY_LEAF_TOL = 1e-12
RELOAD_LEAF_TOL = 1e-6
PREDICTION_TOL = 1e-6


def load_prescaled_test_set(project_root: Path = PROJECT_ROOT) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Loads already-scaled dataset/processed/test.csv (3,264 rows) and exact 31-feature
    ordering from dataset/processed/feature_names.json WITHOUT invoking preprocessor.joblib
    (prevents accidental double scaling).
    """
    test_path = project_root / "dataset" / "processed" / "test.csv"
    fnames_path = project_root / "dataset" / "processed" / "feature_names.json"

    df_test = pd.read_csv(test_path)
    with open(fnames_path, "r") as f:
        meta = json.load(f)
    feature_columns = list(meta["features"])

    X_test = df_test[feature_columns].copy()
    y_test = df_test["Label"].astype(int).copy()
    return X_test, y_test, feature_columns


def evaluate_booster_metrics(
    booster: lgb.Booster,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Computes all nine standardized detection & latency metrics."""
    start_t = time.perf_counter()
    y_prob = np.asarray(booster.predict(X_test), dtype=np.float64)
    elapsed = time.perf_counter() - start_t

    if not np.all(np.isfinite(y_prob)):
        raise ValueError("Booster predictions contain NaN or Inf values.")
    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise ValueError(
            f"Booster predictions outside [0.0, 1.0]: min={float(np.min(y_prob))}, max={float(np.max(y_prob))}"
        )

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "attack_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "attack_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "attack_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "fpr": fpr,
        "fnr": fnr,
        "latency_ms_per_sample": float((elapsed / len(X_test)) * 1000.0),
    }
    return metrics, y_prob


def clone_full_booster(source_booster: lgb.Booster) -> lgb.Booster:
    """Clones all trees of a Booster using model_to_string(num_iteration=-1)."""
    model_str = source_booster.model_to_string(num_iteration=-1)
    cloned = lgb.Booster(model_str=model_str)
    if cloned.num_trees() != source_booster.num_trees():
        raise RuntimeError(
            f"Clone lost trees: source={source_booster.num_trees()}, cloned={cloned.num_trees()}"
        )
    return cloned


def apply_and_verify_leaf_values(
    source_booster: lgb.Booster,
    leaf_coords: List[Tuple[int, int]],
    target_values: np.ndarray,
) -> Tuple[lgb.Booster, float]:
    """
    Clones source_booster with num_iteration=-1, writes target_values via set_leaf_output(),
    verifies in-memory read-back via get_leaf_output() <= 1e-12, and verifies full
    non-leaf dump_model() structural equality.
    """
    modified = clone_full_booster(source_booster)
    max_in_mem_diff = 0.0

    for (tree_id, leaf_idx), new_val in zip(leaf_coords, target_values):
        val_f = float(new_val)
        modified.set_leaf_output(tree_id, leaf_idx, val_f)
        readback = float(modified.get_leaf_output(tree_id, leaf_idx))
        diff = abs(readback - val_f)
        if diff > max_in_mem_diff:
            max_in_mem_diff = diff
        if diff > IN_MEMORY_LEAF_TOL:
            raise AssertionError(
                f"In-memory set/get_leaf_output mismatch at (tree={tree_id}, leaf={leaf_idx}): "
                f"diff={diff:.3e} > {IN_MEMORY_LEAF_TOL:.1e}"
            )

    verify_non_leaf_topology_equal(source_booster, modified)
    return modified, max_in_mem_diff


def verify_existing_artifact_before_replace(
    existing_path: Path,
    source_booster: lgb.Booster,
    candidate_booster: lgb.Booster,
    leaf_coords: List[Tuple[int, int]],
    source_leaves_per_tree: List[int],
    X_test: pd.DataFrame,
) -> Dict[str, float]:
    """
    Safeguard: Before reusing or replacing an existing artifact (e.g., client_0_eps50.0_seed42.txt),
    compares its tree count, exact leaves_per_tree, leaf outputs (<= 1e-6), and predictions
    across all 3,264 test samples (<= 1e-6) against candidate_booster. Raises RuntimeError on mismatch
    without modifying existing_path.
    """
    existing_booster = lgb.Booster(model_file=str(existing_path))
    existing_struct = extract_leaf_structure(existing_booster)

    if existing_booster.num_trees() != candidate_booster.num_trees() or existing_booster.num_trees() != source_booster.num_trees():
        raise RuntimeError(
            f"Existing artifact {existing_path} tree_count={existing_booster.num_trees()} "
            f"differs from candidate={candidate_booster.num_trees()} / source={source_booster.num_trees()}. Aborting!"
        )
    if existing_struct.leaves_per_tree != source_leaves_per_tree:
        raise RuntimeError(
            f"Existing artifact {existing_path} leaves_per_tree mismatch. Aborting without modifying file!"
        )

    max_leaf_diff = 0.0
    for tree_id, leaf_idx in leaf_coords:
        diff = abs(
            float(existing_booster.get_leaf_output(tree_id, leaf_idx))
            - float(candidate_booster.get_leaf_output(tree_id, leaf_idx))
        )
        if diff > max_leaf_diff:
            max_leaf_diff = diff
    if max_leaf_diff > RELOAD_LEAF_TOL:
        raise RuntimeError(
            f"Existing artifact {existing_path} leaf output mismatch (max_diff={max_leaf_diff:.3e} > {RELOAD_LEAF_TOL:.1e}). Aborting!"
        )

    existing_preds = np.asarray(existing_booster.predict(X_test), dtype=np.float64)
    candidate_preds = np.asarray(candidate_booster.predict(X_test), dtype=np.float64)
    max_pred_diff = float(np.max(np.abs(existing_preds - candidate_preds)))
    if max_pred_diff > PREDICTION_TOL:
        raise RuntimeError(
            f"Existing artifact {existing_path} prediction mismatch (max_diff={max_pred_diff:.3e} > {PREDICTION_TOL:.1e}). Aborting!"
        )

    return {
        "existing_vs_candidate_max_leaf_diff": float(max_leaf_diff),
        "existing_vs_candidate_max_pred_diff": float(max_pred_diff),
    }


def save_and_validate_booster(
    source_booster: lgb.Booster,
    modified_booster: lgb.Booster,
    output_path: Path,
    leaf_coords: List[Tuple[int, int]],
    source_leaves_per_tree: List[int],
    X_test: pd.DataFrame,
    guard_existing: bool = True,
) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """
    Saves modified_booster with num_iteration=-1 (after checking any existing file first),
    reloads from disk, verifies full tree & leaves_per_tree equality against source_booster,
    and performs independent leaf (<= 1e-6) and prediction (<= 1e-6) fidelity checks.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    guard_info: Dict[str, Any] = {"existing_artifact_detected": False}

    if guard_existing and output_path.exists():
        guard_stats = verify_existing_artifact_before_replace(
            existing_path=output_path,
            source_booster=source_booster,
            candidate_booster=modified_booster,
            leaf_coords=leaf_coords,
            source_leaves_per_tree=source_leaves_per_tree,
            X_test=X_test,
        )
        guard_info["existing_artifact_detected"] = True
        guard_info["action"] = "verified_match_and_reused"
        guard_info.update(guard_stats)
    else:
        modified_booster.save_model(str(output_path), num_iteration=-1)
        guard_info["action"] = "saved_new_artifact"

    reloaded = lgb.Booster(model_file=str(output_path))
    reloaded_struct = extract_leaf_structure(reloaded)

    if reloaded.num_trees() != modified_booster.num_trees() or reloaded.num_trees() != source_booster.num_trees():
        raise AssertionError(
            f"Tree count mismatch across source={source_booster.num_trees()}, "
            f"modified={modified_booster.num_trees()}, reloaded={reloaded.num_trees()}"
        )
    if reloaded_struct.leaves_per_tree != source_leaves_per_tree:
        raise AssertionError("Reloaded leaves_per_tree differs from source booster!")
    if reloaded_struct.l_total != sum(source_leaves_per_tree):
        raise AssertionError("Reloaded l_total differs from source booster!")

    # Independent leaf-output check
    max_reload_leaf_diff = 0.0
    for tree_id, leaf_idx in leaf_coords:
        diff = abs(
            float(reloaded.get_leaf_output(tree_id, leaf_idx))
            - float(modified_booster.get_leaf_output(tree_id, leaf_idx))
        )
        if diff > max_reload_leaf_diff:
            max_reload_leaf_diff = diff
    if max_reload_leaf_diff > RELOAD_LEAF_TOL:
        raise AssertionError(
            f"Save/reload leaf output diff {max_reload_leaf_diff:.3e} > {RELOAD_LEAF_TOL:.1e}"
        )

    # Independent prediction check across all 3,264 test samples
    in_mem_preds = np.asarray(modified_booster.predict(X_test), dtype=np.float64)
    reload_preds = np.asarray(reloaded.predict(X_test), dtype=np.float64)
    if not np.all(np.isfinite(reload_preds)):
        raise AssertionError("Reloaded predictions contain NaN/Inf.")
    if np.any((reload_preds < 0.0) | (reload_preds > 1.0)):
        raise AssertionError("Reloaded predictions outside [0.0, 1.0].")

    max_reload_pred_diff = float(np.max(np.abs(in_mem_preds - reload_preds)))
    if max_reload_pred_diff > PREDICTION_TOL:
        raise AssertionError(
            f"Save/reload prediction diff {max_reload_pred_diff:.3e} > {PREDICTION_TOL:.1e}"
        )

    return reloaded, {
        "max_reload_leaf_diff": float(max_reload_leaf_diff),
        "max_reload_pred_diff": float(max_reload_pred_diff),
        **guard_info,
    }


def run_stage1a_smoke_test(
    project_root: Path = PROJECT_ROOT,
    c_leaf: float = 2.0,
    nominal_epsilon: float = 50.0,
    delta: float = 1e-5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes Stage 1a ONLY:
    One-seed smoke test on Partition=IID, Client=0, Seed=42, Epsilon=50.0, Delta=1e-5, C_leaf=2.0.
    Does NOT execute Stage 1b or Stage 2.
    """
    partition_type = "iid"
    client_id = 0

    X_test, y_test, feature_columns = load_prescaled_test_set(project_root)
    rel_model_artifact = expected_model_artifact(partition_type, client_id)
    source_path = project_root / rel_model_artifact
    source_booster = lgb.Booster(model_file=str(source_path))

    # 1. Untouched clone fidelity check (num_iteration=-1)
    untouched_clone = clone_full_booster(source_booster)
    orig_preds = np.asarray(source_booster.predict(X_test), dtype=np.float64)
    clone_preds = np.asarray(untouched_clone.predict(X_test), dtype=np.float64)
    max_clone_pred_diff = float(np.max(np.abs(orig_preds - clone_preds)))
    if max_clone_pred_diff > PREDICTION_TOL:
        raise AssertionError(f"Clone prediction diff {max_clone_pred_diff:.3e} > {PREDICTION_TOL:.1e}")

    # 2. Dynamic leaf extraction & pure clipping
    leaf_struct = extract_leaf_structure(source_booster)
    clipped_values, clipped_count = clip_leaf_values(leaf_struct.raw_values, c_leaf=c_leaf)

    # 3. Dynamic sensitivity & Analytical Gaussian calibration
    delta2 = compute_dynamic_sensitivity(leaf_struct.l_total, c_leaf)
    sigma_star, solver_residual = solve_analytical_gaussian_sigma(delta2, nominal_epsilon, delta)

    # 4. Partition-specific CRN perturbation via SeedSequence + default_rng
    base_z, entropy = generate_crn_base_vector(leaf_struct.l_total, partition_type, seed, client_id)
    noise_vec = scale_crn_perturbation(base_z, sigma_star)
    perturbed_values = clipped_values + noise_vec

    # 5. Apply via set_leaf_output(), verify get_leaf_output() & non-leaf dump_model() equality
    modified_booster, max_in_mem_leaf_diff = apply_and_verify_leaf_values(
        source_booster, leaf_struct.leaf_coords, perturbed_values
    )

    # 6. Save & verify canonical output (with non-overwrite safeguard) + Stage 1a staging snapshot
    rel_canonical_out = expected_output_artifact(
        partition_type, client_id, "tier3_noisy", nominal_epsilon=nominal_epsilon, seed=seed
    )
    canonical_out_path = project_root / rel_canonical_out
    reloaded_canonical, reload_diag = save_and_validate_booster(
        source_booster=source_booster,
        modified_booster=modified_booster,
        output_path=canonical_out_path,
        leaf_coords=leaf_struct.leaf_coords,
        source_leaves_per_tree=leaf_struct.leaves_per_tree,
        X_test=X_test,
        guard_existing=True,
    )

    staging_rel_path = f"models/privacy/staging/stage1a_{partition_type}_client_{client_id}_eps{nominal_epsilon}_seed{seed}.txt"
    staging_out_path = project_root / staging_rel_path
    _, staging_diag = save_and_validate_booster(
        source_booster=source_booster,
        modified_booster=modified_booster,
        output_path=staging_out_path,
        leaf_coords=leaf_struct.leaf_coords,
        source_leaves_per_tree=leaf_struct.leaves_per_tree,
        X_test=X_test,
        guard_existing=True,
    )

    # 7. Evaluate reloaded booster across all 3,264 test samples
    metrics, y_prob = evaluate_booster_metrics(reloaded_canonical, X_test, y_test, threshold=0.5)

    # 8. Build & validate complete Stage 1a record
    record_id = f"stage1a_smoke_{partition_type}_tier3_eps{nominal_epsilon}_seed{seed}_client{client_id}"
    client_record = build_client_record(
        record_id=record_id,
        client_id=client_id,
        partition_type=partition_type,
        tier="tier3_noisy",
        tree_count=leaf_struct.tree_count,
        leaves_per_tree=leaf_struct.leaves_per_tree,
        l_total=leaf_struct.l_total,
        metrics=metrics,
        evaluation_type="stage1a_smoke",
        clipping_threshold=c_leaf,
        clipped_leaf_count=clipped_count,
        sensitivity_delta2=delta2,
        nominal_epsilon=nominal_epsilon,
        sigma_star=sigma_star,
        delta=delta,
        seed=seed,
        seed_sequence_entropy=entropy,
        output_artifact=rel_canonical_out,
    )
    validate_client_record(client_record, project_root=project_root)

    # Also compute source booster baseline metrics (read-only) for immediate diagnostic comparison
    source_metrics, _ = evaluate_booster_metrics(source_booster, X_test, y_test, threshold=0.5)

    stage1a_payload = {
        "stage": "stage1a_smoke",
        "status": "completed_awaiting_review",
        "staging_artifact": staging_rel_path,
        "canonical_artifact": rel_canonical_out,
        "feature_count": len(feature_columns),
        "test_samples": int(len(X_test)),
        "raw_leaf_stats": {
            "min": leaf_struct.raw_min,
            "max": leaf_struct.raw_max,
            "mean": leaf_struct.raw_mean,
            "std": leaf_struct.raw_std,
        },
        "diagnostics": {
            "max_clone_pred_diff": max_clone_pred_diff,
            "max_in_mem_leaf_diff": max_in_mem_leaf_diff,
            "solver_residual": solver_residual,
            "canonical_save_reload": reload_diag,
            "staging_save_reload": staging_diag,
            "perturbed_prob_min": float(np.min(y_prob)),
            "perturbed_prob_max": float(np.max(y_prob)),
            "perturbed_prob_mean": float(np.mean(y_prob)),
        },
        "source_client_metrics_reference": source_metrics,
        "client_records": [client_record],
    }

    out_json_path = project_root / "results" / "metrics" / "stage1a_smoke_results.json"
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(stage1a_payload, f, indent=4)

    return stage1a_payload


def _execute_single_client_seed(
    project_root: Path,
    partition_type: str,
    client_id: int,
    seed: int,
    nominal_epsilon: float,
    delta: float,
    c_leaf: float,
    evaluation_type: str,
    record_id_prefix: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    """
    Executes the validated single-seed perturbation, guarded save/reload,
    non-leaf topology verification, repeat-seed determinism check, and 9-metric evaluation.
    """
    rel_model_artifact = expected_model_artifact(partition_type, client_id)
    source_path = project_root / rel_model_artifact
    source_booster = lgb.Booster(model_file=str(source_path))

    # 1. Independent clone with num_iteration=-1
    untouched_clone = clone_full_booster(source_booster)
    orig_preds = np.asarray(source_booster.predict(X_test), dtype=np.float64)
    clone_preds = np.asarray(untouched_clone.predict(X_test), dtype=np.float64)
    max_clone_pred_diff = float(np.max(np.abs(orig_preds - clone_preds)))
    if max_clone_pred_diff > PREDICTION_TOL:
        raise AssertionError(f"Clone prediction diff {max_clone_pred_diff:.3e} > {PREDICTION_TOL:.1e}")

    # 2. Dynamic leaf extraction & pure clipping
    leaf_struct = extract_leaf_structure(source_booster)
    clipped_values, clipped_count = clip_leaf_values(leaf_struct.raw_values, c_leaf=c_leaf)

    # 3. Dynamic sensitivity & Analytical Gaussian calibration
    delta2 = compute_dynamic_sensitivity(leaf_struct.l_total, c_leaf)
    sigma_star, solver_residual = solve_analytical_gaussian_sigma(delta2, nominal_epsilon, delta)

    # 4. CRN perturbation + repeat-seed deterministic reproducibility check
    base_z, entropy = generate_crn_base_vector(leaf_struct.l_total, partition_type, seed, client_id)
    base_z_repeat, entropy_repeat = generate_crn_base_vector(leaf_struct.l_total, partition_type, seed, client_id)
    if entropy != entropy_repeat or not np.array_equal(base_z, base_z_repeat):
        raise AssertionError(f"Deterministic CRN vector reproducibility failed for seed={seed}")

    noise_vec = scale_crn_perturbation(base_z, sigma_star)
    perturbed_values = clipped_values + noise_vec

    # 5. set_leaf_output()/get_leaf_output() & full non-leaf dump_model() equality
    modified_booster, max_in_mem_leaf_diff = apply_and_verify_leaf_values(
        source_booster, leaf_struct.leaf_coords, perturbed_values
    )

    # 6. Guarded save & reload verification (never silently overwrites existing artifacts)
    rel_canonical_out = expected_output_artifact(
        partition_type, client_id, "tier3_noisy", nominal_epsilon=nominal_epsilon, seed=seed
    )
    canonical_out_path = project_root / rel_canonical_out
    reloaded, reload_diag = save_and_validate_booster(
        source_booster=source_booster,
        modified_booster=modified_booster,
        output_path=canonical_out_path,
        leaf_coords=leaf_struct.leaf_coords,
        source_leaves_per_tree=leaf_struct.leaves_per_tree,
        X_test=X_test,
        guard_existing=True,
    )

    # 7. Evaluate reloaded model on approved test set
    metrics, y_prob = evaluate_booster_metrics(reloaded, X_test, y_test, threshold=0.5)

    record_id = f"{record_id_prefix}_{partition_type}_tier3_eps{nominal_epsilon}_seed{seed}_client{client_id}"
    client_record = build_client_record(
        record_id=record_id,
        client_id=client_id,
        partition_type=partition_type,
        tier="tier3_noisy",
        tree_count=leaf_struct.tree_count,
        leaves_per_tree=leaf_struct.leaves_per_tree,
        l_total=leaf_struct.l_total,
        metrics=metrics,
        evaluation_type=evaluation_type,
        clipping_threshold=c_leaf,
        clipped_leaf_count=clipped_count,
        sensitivity_delta2=delta2,
        nominal_epsilon=nominal_epsilon,
        sigma_star=sigma_star,
        delta=delta,
        seed=seed,
        seed_sequence_entropy=entropy,
        output_artifact=rel_canonical_out,
    )
    validate_client_record(client_record, project_root=project_root)

    diag = {
        "seed": int(seed),
        "max_clone_pred_diff": max_clone_pred_diff,
        "max_in_mem_leaf_diff": max_in_mem_leaf_diff,
        "solver_residual": solver_residual,
        "repeat_seed_crn_exact_match": True,
        "save_reload": reload_diag,
        "perturbed_prob_min": float(np.min(y_prob)),
        "perturbed_prob_max": float(np.max(y_prob)),
        "perturbed_prob_mean": float(np.mean(y_prob)),
    }
    return client_record, diag, base_z


def compute_preliminary_ci_summary(
    client_records: List[Dict[str, Any]],
    t_critical: float = 2.776,
) -> Dict[str, Dict[str, float]]:
    """
    Computes mean, sample standard deviation (ddof=1), and 95% Student's t CI
    (mean +/- t_critical * sample_std / sqrt(n)) for all 9 metrics.
    """
    n = len(client_records)
    if n != 5:
        raise ValueError(f"Stage 1b expects exactly n=5 seeds, got {n}")

    summary: Dict[str, Dict[str, float]] = {}
    sqrt_n = math.sqrt(float(n))
    for metric_key in REQUIRED_METRIC_KEYS:
        vals = np.array([float(rec["metrics"][metric_key]) for rec in client_records], dtype=np.float64)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1))
        se_val = float(std_val / sqrt_n)
        half_width = float(t_critical * se_val)
        summary[metric_key] = {
            "n": n,
            "df": n - 1,
            "t_critical": float(t_critical),
            "mean": mean_val,
            "sample_std_ddof1": std_val,
            "standard_error": se_val,
            "ci_95_half_width": half_width,
            "ci_95_lower": float(mean_val - half_width),
            "ci_95_upper": float(mean_val + half_width),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary


def run_stage1b_feasibility_test(
    project_root: Path = PROJECT_ROOT,
    c_leaf: float = 2.0,
    nominal_epsilon: float = 50.0,
    delta: float = 1e-5,
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Executes Stage 1b ONLY:
    Partition=IID, Client=0, Epsilon=50.0, Delta=1e-5, C_leaf=2.0, Seeds=[42, 43, 44, 45, 46].
    Preserves Stage 1a outputs untouched and verifies seed-42 consistency before proceeding.
    """
    seeds = seeds or [42, 43, 44, 45, 46]
    if seeds != [42, 43, 44, 45, 46]:
        raise ValueError(f"Stage 1b seeds must be [42, 43, 44, 45, 46], got {seeds}")

    partition_type = "iid"
    client_id = 0

    stage1a_path = project_root / "results" / "metrics" / "stage1a_smoke_results.json"
    if not stage1a_path.exists():
        raise FileNotFoundError(f"Required Stage 1a report missing: {stage1a_path}")
    with open(stage1a_path, "r") as f:
        stage1a_payload = json.load(f)
    stage1a_rec = stage1a_payload["client_records"][0]

    X_test, y_test, feature_columns = load_prescaled_test_set(project_root)

    records: List[Dict[str, Any]] = []
    per_seed_diagnostics: List[Dict[str, Any]] = []
    z_by_seed: Dict[int, np.ndarray] = {}

    for seed in seeds:
        rec, diag, base_z = _execute_single_client_seed(
            project_root=project_root,
            partition_type=partition_type,
            client_id=client_id,
            seed=seed,
            nominal_epsilon=nominal_epsilon,
            delta=delta,
            c_leaf=c_leaf,
            evaluation_type="stage1b_feasibility",
            record_id_prefix="stage1b_feasibility",
            X_test=X_test,
            y_test=y_test,
        )
        records.append(rec)
        per_seed_diagnostics.append(diag)
        z_by_seed[seed] = base_z

    # Compare seed 42 prediction-derived metrics directly against preserved Stage 1a record
    seed42_rec = records[0]
    deterministic_metric_keys = [k for k in REQUIRED_METRIC_KEYS if k != "latency_ms_per_sample"]
    stage1a_vs_1b_diffs = {
        k: abs(float(seed42_rec["metrics"][k]) - float(stage1a_rec["metrics"][k]))
        for k in deterministic_metric_keys
    }
    for k, diff in stage1a_vs_1b_diffs.items():
        if diff > 1e-12:
            raise RuntimeError(f"Stage 1b seed 42 metric '{k}' differs from Stage 1a by {diff:.3e}!")

    # Verify no noise vector reuse across different seeds
    distinct_pairs = []
    for idx_a in range(len(seeds)):
        for idx_b in range(idx_a + 1, len(seeds)):
            sa, sb = seeds[idx_a], seeds[idx_b]
            if np.allclose(z_by_seed[sa], z_by_seed[sb]):
                raise AssertionError(f"Noise vector collision detected between seeds {sa} and {sb}!")
            distinct_pairs.append({"seed_a": sa, "seed_b": sb, "distinct": True})

    statistical_summary = compute_preliminary_ci_summary(records, t_critical=2.776)

    # Read-only source client 0 reference
    source_booster = lgb.Booster(model_file=str(project_root / expected_model_artifact(partition_type, client_id)))
    source_metrics, _ = evaluate_booster_metrics(source_booster, X_test, y_test, threshold=0.5)

    stage1b_payload = {
        "stage": "stage1b_feasibility",
        "status": "completed_awaiting_review",
        "experiment_scope": {
            "partition_type": partition_type,
            "client_id": client_id,
            "nominal_epsilon": nominal_epsilon,
            "delta": delta,
            "clipping_threshold": c_leaf,
            "seeds": seeds,
            "feature_count": len(feature_columns),
            "test_samples": int(len(X_test)),
        },
        "statistical_parameters": {
            "n": 5,
            "df": 4,
            "t_critical": 2.776,
            "std_ddof": 1,
            "formula": "mean +/- 2.776 * sample_std_ddof1 / sqrt(5)",
        },
        "scientific_disclaimer": (
            "This is a preliminary fixed-topology conditional-noise experiment. "
            "The sensitivity calculation does not establish end-to-end differential privacy "
            "for data-dependent LightGBM topology. No formal end-to-end DP guarantee is claimed. "
            "Results measure empirical utility degradation and reproducibility under the specified "
            "experimental assumptions only. Five seeds provide preliminary feasibility diagnostics, "
            "not statistically conclusive evidence (two-sided 5-pair Wilcoxon p_min = 0.0625 > 0.05)."
        ),
        "reproducibility_checks": {
            "all_seeds_repeat_deterministic": all(d["repeat_seed_crn_exact_match"] for d in per_seed_diagnostics),
            "pairwise_cross_seed_distinct_count": len(distinct_pairs),
            "cross_seed_distinctness": distinct_pairs,
            "stage1a_seed42_metric_max_abs_diff": float(max(stage1a_vs_1b_diffs.values())),
        },
        "warnings_failures_deviations": [],
        "source_client_metrics_reference": source_metrics,
        "per_seed_diagnostics": per_seed_diagnostics,
        "client_records": records,
        "statistical_summary": statistical_summary,
    }

    out_json_path = project_root / "results" / "metrics" / "stage1b_feasibility_results.json"
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(stage1b_payload, f, indent=4)

    return stage1b_payload


def load_persisted_ensemble_weights(partition_type: str, project_root: Path = PROJECT_ROOT) -> Dict[str, float]:
    """Loads verbatim Phase 4 sample weights from ensemble_meta.json without recalculation."""
    meta_path = project_root / "models" / "federated" / partition_type / "ensemble_meta.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)
    weights = {str(k): float(v) for k, v in meta["client_weights"].items()}
    if set(weights.keys()) != {"0", "1", "2"}:
        raise ValueError(f"Expected client_weights keys {{'0','1','2'}}, got {set(weights.keys())}")
    for cid_str, w in weights.items():
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Invalid ensemble weight for client {cid_str}: {w}")
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"Ensemble weights sum {sum(weights.values())} differs from 1.0")
    return weights


def evaluate_soft_voting_ensemble(
    client_boosters: Dict[int, lgb.Booster],
    client_weights: Dict[str, float],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Evaluates sample-weighted soft-voting aggregation:
        P_global(y=1|x) = sum_{k=0}^2 w_k * P_k(y=1|x)
    """
    weighted_prob = np.zeros(len(X_test), dtype=np.float64)
    start_t = time.perf_counter()
    for cid in (0, 1, 2):
        p_k = np.asarray(client_boosters[cid].predict(X_test), dtype=np.float64)
        if not np.all(np.isfinite(p_k)) or np.any((p_k < 0.0) | (p_k > 1.0)):
            raise ValueError(f"Client {cid} predicted invalid probabilities during ensemble evaluation.")
        weighted_prob += float(client_weights[str(cid)]) * p_k
    elapsed = time.perf_counter() - start_t

    if not np.all(np.isfinite(weighted_prob)):
        raise ValueError("Weighted ensemble probabilities contain NaN or Inf.")
    weighted_prob = np.clip(weighted_prob, 0.0, 1.0)

    y_pred = (weighted_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "attack_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "attack_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "attack_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, weighted_prob)),
        "fpr": fpr,
        "fnr": fnr,
        "latency_ms_per_sample": float((elapsed / len(X_test)) * 1000.0),
    }
    return metrics, weighted_prob


def run_option_c_bounded_completion(
    project_root: Path = PROJECT_ROOT,
    c_leaf: float = 2.0,
) -> Dict[str, Any]:
    """
    Executes Option C ONLY:
    Completes deterministic Tier 1 (untouched) and Tier 2 (clipped zero-noise, eps='inf')
    client and ensemble baselines for both IID and Non-IID partitions, reproduces Phase 4
    benchmarks from federated_evaluation.json, validates ensemble weights against
    ensemble_meta.json, and saves results/metrics/privacy_utility_tradeoff.json.
    Does NOT execute any Stage 2 Tier 3 noise sweeps or modify Stage 1a/1b/Phase 3/4 files.
    """
    X_test, y_test, feature_columns = load_prescaled_test_set(project_root)

    with open(project_root / "results" / "metrics" / "federated_evaluation.json", "r") as f:
        fed_eval = json.load(f)
    phase4_ref = {
        "iid": fed_eval["comparison"]["Federated_IID_Ensemble"],
        "non_iid": fed_eval["comparison"]["Federated_Non_IID_Ensemble"],
    }

    all_client_records: List[Dict[str, Any]] = []
    client_records_by_id: Dict[str, Dict[str, Any]] = {}
    all_ensemble_records: List[Dict[str, Any]] = []
    structural_diagnostics: Dict[str, Any] = {"iid": {}, "non_iid": {}}
    phase4_reproduction_checks: Dict[str, Dict[str, float]] = {}

    for ptype in ("iid", "non_iid"):
        weights = load_persisted_ensemble_weights(ptype, project_root=project_root)

        # --- Tier 1: Untouched Phase 4 Clients & Soft-Voting Ensemble ---
        t1_boosters: Dict[int, lgb.Booster] = {}
        t1_record_ids: List[str] = []
        for cid in (0, 1, 2):
            src_rel = expected_model_artifact(ptype, cid)
            src_booster = lgb.Booster(model_file=str(project_root / src_rel))
            t1_boosters[cid] = src_booster

            # Clone check (num_iteration=-1)
            untouched_clone = clone_full_booster(src_booster)
            p_src = np.asarray(src_booster.predict(X_test), dtype=np.float64)
            p_clone = np.asarray(untouched_clone.predict(X_test), dtype=np.float64)
            max_clone_diff = float(np.max(np.abs(p_src - p_clone)))
            if max_clone_diff > PREDICTION_TOL:
                raise AssertionError(f"Tier 1 clone diff {max_clone_diff:.3e} > {PREDICTION_TOL:.1e}")

            struct = extract_leaf_structure(src_booster)
            c_metrics, _ = evaluate_booster_metrics(src_booster, X_test, y_test, threshold=0.5)

            rid = f"option_c_{ptype}_tier1_client{cid}"
            crec = build_client_record(
                record_id=rid,
                client_id=cid,
                partition_type=ptype,
                tier="tier1_untouched",
                tree_count=struct.tree_count,
                leaves_per_tree=struct.leaves_per_tree,
                l_total=struct.l_total,
                metrics=c_metrics,
                evaluation_type="option_c_bounded_completion",
            )
            validate_client_record(crec, project_root=project_root)
            all_client_records.append(crec)
            client_records_by_id[rid] = crec
            t1_record_ids.append(rid)

            structural_diagnostics[ptype][f"client_{cid}"] = {
                "tree_count": struct.tree_count,
                "leaves_per_tree_uniform": len(set(struct.leaves_per_tree)) == 1,
                "leaves_per_tree_sample": struct.leaves_per_tree[0],
                "l_total": struct.l_total,
                "raw_leaf_min": struct.raw_min,
                "raw_leaf_max": struct.raw_max,
                "raw_leaf_mean": struct.raw_mean,
                "raw_leaf_std": struct.raw_std,
                "tier1_max_clone_pred_diff": max_clone_diff,
            }

        t1_ens_metrics, _ = evaluate_soft_voting_ensemble(t1_boosters, weights, X_test, y_test, threshold=0.5)
        t1_ens_rec = build_ensemble_record(
            ensemble_record_id=f"option_c_{ptype}_tier1_ensemble",
            partition_type=ptype,
            tier="tier1_untouched",
            client_weights=weights,
            client_record_ids=t1_record_ids,
            metrics=t1_ens_metrics,
            evaluation_type="option_c_bounded_completion",
        )
        validate_ensemble_record(t1_ens_rec, client_records_by_id, project_root=project_root)
        all_ensemble_records.append(t1_ens_rec)

        # Verify exact reproduction of Phase 4 authoritative federated_evaluation.json
        ref = phase4_ref[ptype]
        metric_pair_map = {
            "accuracy": "accuracy",
            "attack_precision": "precision",
            "attack_recall": "recall",
            "attack_f1": "f1_score",
            "macro_f1": "macro_f1",
            "roc_auc": "roc_auc",
            "fpr": "fpr",
            "fnr": "fnr",
        }
        diffs = {
            k_p5: abs(float(t1_ens_metrics[k_p5]) - float(ref[k_p4]))
            for k_p5, k_p4 in metric_pair_map.items()
        }
        for k_p5, diff in diffs.items():
            if diff > 1e-6:
                raise AssertionError(
                    f"Phase 4 Tier 1 {ptype} reproduction mismatch on {k_p5}: diff={diff:.3e} > 1e-6"
                )
        phase4_reproduction_checks[ptype] = diffs

        # --- Tier 2: Deterministic Clipped Zero-Noise Control (eps='inf', sigma*=0.0, seed=None) ---
        t2_boosters: Dict[int, lgb.Booster] = {}
        t2_record_ids: List[str] = []
        for cid in (0, 1, 2):
            src_booster = t1_boosters[cid]
            struct = extract_leaf_structure(src_booster)
            clipped_vals, clipped_count = clip_leaf_values(struct.raw_values, c_leaf=c_leaf)
            delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf)

            modified_booster, max_in_mem_diff = apply_and_verify_leaf_values(
                src_booster, struct.leaf_coords, clipped_vals
            )
            rel_out = expected_output_artifact(ptype, cid, "tier2_clipped_zero_noise")
            reloaded_booster, reload_diag = save_and_validate_booster(
                source_booster=src_booster,
                modified_booster=modified_booster,
                output_path=project_root / rel_out,
                leaf_coords=struct.leaf_coords,
                source_leaves_per_tree=struct.leaves_per_tree,
                X_test=X_test,
                guard_existing=True,
            )
            t2_boosters[cid] = reloaded_booster

            c_metrics, _ = evaluate_booster_metrics(reloaded_booster, X_test, y_test, threshold=0.5)
            rid = f"option_c_{ptype}_tier2_inf_client{cid}"
            crec = build_client_record(
                record_id=rid,
                client_id=cid,
                partition_type=ptype,
                tier="tier2_clipped_zero_noise",
                tree_count=struct.tree_count,
                leaves_per_tree=struct.leaves_per_tree,
                l_total=struct.l_total,
                metrics=c_metrics,
                evaluation_type="option_c_bounded_completion",
                clipping_threshold=c_leaf,
                clipped_leaf_count=clipped_count,
                sensitivity_delta2=delta2,
                nominal_epsilon="inf",
                sigma_star=0.0,
                delta=None,
                seed=None,
                seed_sequence_entropy=None,
                output_artifact=rel_out,
            )
            validate_client_record(crec, project_root=project_root)
            all_client_records.append(crec)
            client_records_by_id[rid] = crec
            t2_record_ids.append(rid)

            structural_diagnostics[ptype][f"client_{cid}"].update({
                "tier2_clipped_leaf_count": clipped_count,
                "tier2_sensitivity_delta2": delta2,
                "tier2_max_in_mem_leaf_diff": max_in_mem_diff,
                "tier2_save_reload": reload_diag,
            })

        t2_ens_metrics, _ = evaluate_soft_voting_ensemble(t2_boosters, weights, X_test, y_test, threshold=0.5)
        t2_ens_rec = build_ensemble_record(
            ensemble_record_id=f"option_c_{ptype}_tier2_inf_ensemble",
            partition_type=ptype,
            tier="tier2_clipped_zero_noise",
            client_weights=weights,
            client_record_ids=t2_record_ids,
            metrics=t2_ens_metrics,
            evaluation_type="option_c_bounded_completion",
            nominal_epsilon="inf",
            delta=None,
            seed=None,
        )
        validate_ensemble_record(t2_ens_rec, client_records_by_id, project_root=project_root)
        all_ensemble_records.append(t2_ens_rec)

    payload = {
        "phase": "phase5_option_c_bounded_completion",
        "status": "completed",
        "authorized_tiers": ["tier1_untouched", "tier2_clipped_zero_noise"],
        "tier3_sweep_executed": False,
        "test_set_identifier": "dataset/processed/test.csv (N=3264)",
        "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
        "feature_count": len(feature_columns),
        "classification_threshold": 0.5,
        "clipping_threshold": c_leaf,
        "stage1_reference_reports": {
            "stage1a_smoke": "results/metrics/stage1a_smoke_results.json",
            "stage1b_feasibility": "results/metrics/stage1b_feasibility_results.json",
        },
        "discontinuation_rationale": (
            "Further Tier 3 Gaussian noise sweeps across epsilon in {1.0, 5.0, 10.0} were "
            "discontinued under Option C because preliminary Stage 1b feasibility experiments on IID "
            "Client 0 at nominal epsilon=50.0 (sigma*=40.85, ~813x empirical leaf std 0.050) already "
            "demonstrated severe utility degradation (mean Attack F1 12.46% vs 78.35%, mean Accuracy "
            "50.29% vs 94.55%, mean ROC-AUC 0.3328 vs 0.9620), while the conditional fixed-topology "
            "sensitivity bound Delta_2 = 2*C_leaf*sqrt(L_total) does not establish end-to-end "
            "Differential Privacy for data-dependent LightGBM tree structures. Future work requiring "
            "formal privacy guarantees should adopt a formally differentially private tree-learning "
            "mechanism (e.g., DP-GBDT using randomized split selection)."
        ),
        "scientific_disclaimer": (
            "Tier 1 and Tier 2 are deterministic unperturbed and clipped zero-noise baselines respectively; "
            "neither establishes Differential Privacy. Stage 1a and Stage 1b were preliminary fixed-topology "
            "conditional-noise experiments and do not establish end-to-end Differential Privacy. "
            "Under ROC-AUC < 0.5 observed in Stage 1b, values below 0.5 reflect inverse ranking association "
            "caused by random leaf perturbation signs rather than automatic proof of zero information. "
            "Estimated summed margin noise std (sqrt(150) * 40.85 ~= 500.3) is conditional on independent, "
            "equal-variance leaf noise contributions across 150 trees visited per sample."
        ),
        "phase4_reproduction_checks": phase4_reproduction_checks,
        "structural_diagnostics": structural_diagnostics,
        "client_records": all_client_records,
        "ensemble_records": all_ensemble_records,
    }

    out_path = project_root / "results" / "metrics" / "privacy_utility_tradeoff.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=4)

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5 Privacy Evaluator")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["1a", "1b", "option_c"],
        required=True,
        help="Authorized stage to execute",
    )
    args = parser.parse_args()

    if args.stage == "1a":
        res = run_stage1a_smoke_test()
        rec = res["client_records"][0]
        print("[Stage 1a] Completed successfully.")
        print(f"Trees={rec['tree_count']}, L_total={rec['l_total']}, Clipped={rec['clipped_leaf_count']}")
        print(f"Delta_2={rec['sensitivity_delta2']:.4f}, Sigma*={rec['sigma_star']:.6f}")
        print(f"Metrics={json.dumps(rec['metrics'], indent=2)}")
    elif args.stage == "1b":
        res = run_stage1b_feasibility_test()
        print("[Stage 1b] Completed successfully across 5 seeds.")
        print(json.dumps(res["statistical_summary"], indent=2))
    elif args.stage == "option_c":
        res = run_option_c_bounded_completion()
        print("[Option C] Completed deterministic Tier 1 & Tier 2 baselines successfully.")
        for erec in res["ensemble_records"]:
            print(
                f"{erec['ensemble_record_id']}: Acc={erec['metrics']['accuracy']*100:.2f}%, "
                f"F1={erec['metrics']['attack_f1']*100:.2f}%, AUC={erec['metrics']['roc_auc']:.4f}"
            )
