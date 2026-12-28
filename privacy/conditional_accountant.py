"""
OLD EXPERIMENT, kept for comparison. You do not need it to understand the main method.
PURPOSE: Part of the first privacy idea (noise on finished trees).
NOW:     In the main method, federated_learning/privacy_noise.py is used.

Original notes:
Conditional noise-calibration metadata builder and relational schema validator.

Explicitly disclaims formal record-level, model-level, or patient-level
Differential Privacy guarantees and tracks per-client and ensemble metadata
under Tier 1, Tier 2, and Tier 3 rules.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import lightgbm as lgb

from privacy.clipping import extract_leaf_structure, clip_leaf_values
from privacy.differential_privacy import PARTITION_CODE

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_METRIC_KEYS = (
    "accuracy",
    "attack_precision",
    "attack_recall",
    "attack_f1",
    "macro_f1",
    "roc_auc",
    "fpr",
    "fnr",
    "latency_ms_per_sample",
)

PROHIBITED_ENSEMBLE_CLIENT_FIELDS = (
    "tree_count",
    "leaves_per_tree",
    "l_total",
    "sensitivity_delta2",
    "sigma_star",
    "seed_sequence_entropy",
    "clipped_leaf_count",
    "clipping_threshold",
    "model_artifact",
    "output_artifact",
    "num_iteration_export",
)

PRIVACY_CLAIM_STATUS_BY_TIER = {
    "tier1_untouched": "none_baseline_only",
    "tier2_clipped_zero_noise": "none_deterministic_control_only",
    "tier3_noisy": "none_nominal_calibration_only",
}


def compute_dynamic_sensitivity(l_total: int, c_leaf: float) -> float:
    """
    Computes conditional fixed-topology L2 leaf-vector sensitivity:
        Delta_2 = 2 * C_leaf * sqrt(L_total)
    Valid strictly as a nominal calibration bound conditioned on fixed public topology
    and fixed vector dimension L_total.
    """
    if l_total <= 0:
        raise ValueError(f"l_total must be positive, got {l_total}")
    if c_leaf <= 0.0:
        raise ValueError(f"c_leaf must be positive, got {c_leaf}")
    return float(2.0 * float(c_leaf) * math.sqrt(float(l_total)))


def expected_model_artifact(partition_type: str, client_id: int) -> str:
    """Derives the canonical Phase 4 source booster path."""
    return f"models/federated/{partition_type}/client_{client_id}_booster.txt"


def expected_output_artifact(
    partition_type: str,
    client_id: int,
    tier: str,
    nominal_epsilon: Optional[Union[float, str]] = None,
    seed: Optional[int] = None,
) -> Optional[str]:
    """Derives the expected Phase 5 output booster path by tier."""
    if tier == "tier1_untouched":
        return None
    if tier == "tier2_clipped_zero_noise":
        return f"models/privacy/{partition_type}/client_{client_id}_epsinf_deterministic.txt"
    if tier == "tier3_noisy":
        return f"models/privacy/{partition_type}/client_{client_id}_eps{nominal_epsilon}_seed{seed}.txt"
    raise ValueError(f"Unknown tier '{tier}'")


def _default_notes(tier: str, seed_sequence_entropy: Optional[List[int]]) -> tuple[str, str]:
    if tier == "tier1_untouched":
        return (
            "No stochastic perturbation applied.",
            "Tier 1 is the untouched Phase 4 baseline model. It provides no Differential Privacy guarantee.",
        )
    if tier == "tier2_clipped_zero_noise":
        return (
            "Tier 2 is deterministic zero-noise clamping; no RNG sampling executed.",
            "Tier 2 is a deterministic clipped control reference. It provides no Differential Privacy guarantee.",
        )
    if tier == "tier3_noisy":
        return (
            (
                f"CRN via SeedSequence({seed_sequence_entropy}) + default_rng is experimental "
                "variance reduction within each client across epsilon values only. "
                "It is not a privacy mechanism."
            ),
            (
                "Epsilon is a nominal noise-calibration parameter under fixed-topology assumptions. "
                "It is not a valid record-level sensitivity bound or DP guarantee for the released model."
            ),
        )
    raise ValueError(f"Unknown tier '{tier}'")


def build_client_record(
    record_id: str,
    client_id: int,
    partition_type: str,
    tier: str,
    tree_count: int,
    leaves_per_tree: List[int],
    l_total: int,
    metrics: Dict[str, float],
    evaluation_type: str,
    clipping_threshold: Optional[float] = None,
    clipped_leaf_count: int = 0,
    sensitivity_delta2: Optional[float] = None,
    nominal_epsilon: Optional[Union[float, str]] = None,
    sigma_star: float = 0.0,
    delta: Optional[float] = None,
    seed: Optional[int] = None,
    seed_sequence_entropy: Optional[List[int]] = None,
    output_artifact: Optional[str] = None,
    test_set_identifier: str = "dataset/processed/test.csv (N=3264)",
    preprocessing_mode: str = "pre_scaled_test_csv_no_retransform",
    classification_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Builds a tier-compliant client reproducibility record."""
    if tier not in PRIVACY_CLAIM_STATUS_BY_TIER:
        raise ValueError(f"Unsupported tier '{tier}'")

    crn_note, scope_disclaimer = _default_notes(tier, seed_sequence_entropy)
    num_iter_export = None if tier == "tier1_untouched" else -1

    return {
        "record_id": record_id,
        "client_id": int(client_id),
        "partition_type": partition_type,
        "tier": tier,
        "model_artifact": expected_model_artifact(partition_type, int(client_id)),
        "output_artifact": output_artifact,
        "tree_count": int(tree_count),
        "leaves_per_tree": [int(x) for x in leaves_per_tree],
        "l_total": int(l_total),
        "num_iteration_export": num_iter_export,
        "clipping_threshold": float(clipping_threshold) if clipping_threshold is not None else None,
        "clipped_leaf_count": int(clipped_leaf_count),
        "sensitivity_delta2": float(sensitivity_delta2) if sensitivity_delta2 is not None else None,
        "nominal_epsilon": nominal_epsilon,
        "sigma_star": float(sigma_star),
        "delta": float(delta) if delta is not None else None,
        "seed": int(seed) if seed is not None else None,
        "seed_sequence_entropy": list(seed_sequence_entropy) if seed_sequence_entropy is not None else None,
        "privacy_claim_status": PRIVACY_CLAIM_STATUS_BY_TIER[tier],
        "test_set_identifier": test_set_identifier,
        "preprocessing_mode": preprocessing_mode,
        "classification_threshold": float(classification_threshold),
        "evaluation_type": evaluation_type,
        "evaluation_unit": f"client_{int(client_id)}_individual",
        "metrics": {k: float(metrics[k]) for k in REQUIRED_METRIC_KEYS},
        "crn_note": crn_note,
        "scope_disclaimer": scope_disclaimer,
    }


def build_ensemble_record(
    ensemble_record_id: str,
    partition_type: str,
    tier: str,
    client_weights: Dict[str, float],
    client_record_ids: List[str],
    metrics: Dict[str, float],
    evaluation_type: str,
    nominal_epsilon: Optional[Union[float, str]] = None,
    delta: Optional[float] = None,
    seed: Optional[int] = None,
    test_set_identifier: str = "dataset/processed/test.csv (N=3264)",
    preprocessing_mode: str = "pre_scaled_test_csv_no_retransform",
    classification_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Builds a tier-compliant ensemble record without singular client-specific scalar fields."""
    if tier not in PRIVACY_CLAIM_STATUS_BY_TIER:
        raise ValueError(f"Unsupported tier '{tier}'")

    entropy_placeholder = [PARTITION_CODE[partition_type], seed, "k"] if tier == "tier3_noisy" else None
    crn_note, scope_disclaimer = _default_notes(tier, entropy_placeholder)
    if tier == "tier1_untouched":
        scope_disclaimer = (
            "Tier 1 is the untouched Phase 4 baseline ensemble. It provides no Differential Privacy guarantee."
        )

    return {
        "ensemble_record_id": ensemble_record_id,
        "partition_type": partition_type,
        "tier": tier,
        "nominal_epsilon": nominal_epsilon,
        "delta": float(delta) if delta is not None else None,
        "seed": int(seed) if seed is not None else None,
        "evaluation_type": evaluation_type,
        "evaluation_unit": f"ensemble_{partition_type}",
        "ensemble_weights_source": f"models/federated/{partition_type}/ensemble_meta.json",
        "client_weights": {str(k): float(v) for k, v in client_weights.items()},
        "client_record_ids": list(client_record_ids),
        "privacy_claim_status": PRIVACY_CLAIM_STATUS_BY_TIER[tier],
        "test_set_identifier": test_set_identifier,
        "preprocessing_mode": preprocessing_mode,
        "classification_threshold": float(classification_threshold),
        "metrics": {k: float(metrics[k]) for k in REQUIRED_METRIC_KEYS},
        "crn_note": crn_note,
        "scope_disclaimer": scope_disclaimer,
    }


def validate_client_record(
    rec: Dict[str, Any],
    project_root: Path = PROJECT_ROOT,
    expected_output_path_override: Optional[str] = None,
) -> None:
    """
    Validates all Tier 1/2/3 client-record rules, dynamic topology against source & saved output
    boosters, and exact clipping count against source leaves.
    """
    ptype = rec["partition_type"]
    cid = rec["client_id"]
    tier = rec["tier"]

    exp_model = expected_model_artifact(ptype, cid)
    assert rec["model_artifact"] == exp_model, f"model_artifact mismatch: {rec['model_artifact']} != {exp_model}"

    src_booster = lgb.Booster(model_file=str(project_root / rec["model_artifact"]))
    src_struct = extract_leaf_structure(src_booster)
    assert rec["tree_count"] == src_struct.tree_count
    assert rec["leaves_per_tree"] == src_struct.leaves_per_tree
    assert rec["l_total"] == sum(src_struct.leaves_per_tree)

    for mk in REQUIRED_METRIC_KEYS:
        assert mk in rec["metrics"] and math.isfinite(rec["metrics"][mk]), f"Invalid metric {mk}"

    assert rec["preprocessing_mode"] == "pre_scaled_test_csv_no_retransform"
    assert rec["classification_threshold"] == 0.5
    assert rec["evaluation_unit"] == f"client_{cid}_individual"

    if tier == "tier1_untouched":
        assert rec["output_artifact"] is None
        assert rec["num_iteration_export"] is None
        assert rec["nominal_epsilon"] is None
        assert rec["sigma_star"] == 0.0
        assert rec["delta"] is None
        assert rec["clipping_threshold"] is None
        assert rec["clipped_leaf_count"] == 0
        assert rec["sensitivity_delta2"] is None
        assert rec["seed"] is None
        assert rec["seed_sequence_entropy"] is None
        assert rec["privacy_claim_status"] == "none_baseline_only"
    elif tier in ("tier2_clipped_zero_noise", "tier3_noisy"):
        exp_out = expected_output_path_override or expected_output_artifact(
            ptype, cid, tier, rec["nominal_epsilon"], rec["seed"]
        )
        assert rec["output_artifact"] is not None
        assert rec["output_artifact"] == exp_out, f"output_artifact {rec['output_artifact']} != {exp_out}"
        assert rec["num_iteration_export"] == -1
        assert rec["clipping_threshold"] == 2.0

        _, actual_clipped_count = clip_leaf_values(src_struct.raw_values, c_leaf=rec["clipping_threshold"])
        assert rec["clipped_leaf_count"] == actual_clipped_count
        expected_delta2 = compute_dynamic_sensitivity(rec["l_total"], rec["clipping_threshold"])
        assert abs(rec["sensitivity_delta2"] - expected_delta2) <= 1e-6

        # Reload saved output artifact and verify full tree & leaf-count topology preservation
        out_booster = lgb.Booster(model_file=str(project_root / rec["output_artifact"]))
        out_struct = extract_leaf_structure(out_booster)
        assert out_struct.tree_count == src_struct.tree_count == rec["tree_count"]
        assert out_struct.leaves_per_tree == src_struct.leaves_per_tree == rec["leaves_per_tree"]
        assert out_struct.l_total == src_struct.l_total == rec["l_total"]

        if tier == "tier2_clipped_zero_noise":
            assert rec["nominal_epsilon"] == "inf"
            assert rec["sigma_star"] == 0.0
            assert rec["delta"] is None
            assert rec["seed"] is None
            assert rec["seed_sequence_entropy"] is None
            assert rec["privacy_claim_status"] == "none_deterministic_control_only"
        else:
            assert isinstance(rec["nominal_epsilon"], (int, float)) and rec["nominal_epsilon"] > 0.0
            assert rec["sigma_star"] > 0.0
            assert rec["delta"] == 1e-5
            assert isinstance(rec["seed"], int)
            assert rec["seed_sequence_entropy"] == [PARTITION_CODE[ptype], rec["seed"], cid]
            assert rec["privacy_claim_status"] == "none_nominal_calibration_only"
            assert "not a privacy mechanism" in rec["crn_note"]
            assert "not a valid record-level sensitivity bound or DP guarantee" in rec["scope_disclaimer"]
    else:
        raise AssertionError(f"Unknown tier '{tier}'")


def validate_ensemble_record(
    ens_rec: Dict[str, Any],
    client_records_by_id: Dict[str, Dict[str, Any]],
    project_root: Path = PROJECT_ROOT,
) -> None:
    """
    Validates ensemble metadata, prohibited singular fields, referential integrity to 3 distinct
    client records {0, 1, 2}, and exact Phase 4 ensemble_meta.json weight fidelity (<= 1e-12).
    """
    for bad_field in PROHIBITED_ENSEMBLE_CLIENT_FIELDS:
        assert bad_field not in ens_rec, f"Prohibited client field '{bad_field}' present in ensemble record!"

    ptype = ens_rec["partition_type"]
    tier = ens_rec["tier"]
    exp_source = f"models/federated/{ptype}/ensemble_meta.json"
    assert ens_rec["ensemble_weights_source"] == exp_source

    for mk in REQUIRED_METRIC_KEYS:
        assert mk in ens_rec["metrics"] and math.isfinite(ens_rec["metrics"][mk]), f"Invalid metric {mk}"

    if tier == "tier1_untouched":
        assert ens_rec["nominal_epsilon"] is None
        assert ens_rec["delta"] is None
        assert ens_rec["seed"] is None
        assert ens_rec["privacy_claim_status"] == "none_baseline_only"
    elif tier == "tier2_clipped_zero_noise":
        assert ens_rec["nominal_epsilon"] == "inf"
        assert ens_rec["delta"] is None
        assert ens_rec["seed"] is None
        assert ens_rec["privacy_claim_status"] == "none_deterministic_control_only"
    elif tier == "tier3_noisy":
        assert isinstance(ens_rec["nominal_epsilon"], (int, float)) and ens_rec["nominal_epsilon"] > 0.0
        assert ens_rec["delta"] == 1e-5
        assert isinstance(ens_rec["seed"], int)
        assert ens_rec["privacy_claim_status"] == "none_nominal_calibration_only"
    else:
        raise AssertionError(f"Unknown tier '{tier}'")

    # Referential integrity
    cids = ens_rec["client_record_ids"]
    assert len(cids) == 3 and len(set(cids)) == 3, "client_record_ids must contain 3 distinct IDs"
    referenced = []
    for rid in cids:
        assert rid in client_records_by_id, f"Missing referenced client_record_id '{rid}'"
        crec = client_records_by_id[rid]
        assert crec["partition_type"] == ptype
        assert crec["tier"] == tier
        assert crec["nominal_epsilon"] == ens_rec["nominal_epsilon"]
        assert crec["seed"] == ens_rec["seed"]
        referenced.append(crec)

    ref_client_ids = {crec["client_id"] for crec in referenced}
    assert ref_client_ids == {0, 1, 2}, f"Referenced client IDs must be {{0, 1, 2}}, got {ref_client_ids}"
    assert {str(cid) for cid in ref_client_ids} == set(ens_rec["client_weights"].keys())

    # Exact Phase 4 weight verification
    with open(project_root / exp_source, "r") as f:
        meta = json.load(f)
    meta_weights = meta["client_weights"]

    weights_map = ens_rec["client_weights"]
    for cid_str in ("0", "1", "2"):
        w = weights_map[cid_str]
        assert math.isfinite(w) and w >= 0.0
        assert abs(w - float(meta_weights[cid_str])) <= 1e-12
    assert abs(sum(weights_map.values()) - 1.0) <= 1e-6
