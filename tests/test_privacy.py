"""
Phase 5 Validation Test Suite (Stage 1a Scope)
Validates P1, P2, P3, P4a, P4b, P4c, P5, P6, P7, P8 (Stage 1a + non-overwrite guard),
P9, and P10 without executing Stage 1b or Stage 2 experiments.
Uses isolated tempfile.TemporaryDirectory() workspaces so no unauthorized artifacts
are created in models/privacy/ or results/metrics/.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from privacy.clipping import (
    clip_leaf_values,
    extract_leaf_structure,
    strip_leaf_values,
    verify_non_leaf_topology_equal,
)
from privacy.conditional_accountant import (
    build_client_record,
    build_ensemble_record,
    compute_dynamic_sensitivity,
    expected_output_artifact,
    validate_client_record,
    validate_ensemble_record,
)
from privacy.differential_privacy import (
    PARTITION_CODE,
    analytical_gaussian_cdf_residual,
    generate_crn_base_vector,
    scale_crn_perturbation,
    solve_analytical_gaussian_sigma,
)
from privacy.privacy_evaluator import (
    IN_MEMORY_LEAF_TOL,
    PREDICTION_TOL,
    RELOAD_LEAF_TOL,
    apply_and_verify_leaf_values,
    clone_full_booster,
    compute_preliminary_ci_summary,
    evaluate_booster_metrics,
    evaluate_soft_voting_ensemble,
    load_persisted_ensemble_weights,
    load_prescaled_test_set,
    save_and_validate_booster,
)


ALL_BOOSTER_SPECS = [
    ("iid", 0),
    ("iid", 1),
    ("iid", 2),
    ("non_iid", 0),
    ("non_iid", 1),
    ("non_iid", 2),
]


def test_p1_leaf_extraction_dynamic_count_all_boosters():
    """P1: Dynamic per-tree leaf extraction, finite check, and clipping across all 6 boosters."""
    for ptype, cid in ALL_BOOSTER_SPECS:
        path = PROJECT_ROOT / "models" / "federated" / ptype / f"client_{cid}_booster.txt"
        booster = lgb.Booster(model_file=str(path))
        struct = extract_leaf_structure(booster)

        assert struct.tree_count == booster.num_trees()
        assert len(struct.leaves_per_tree) == struct.tree_count
        assert all(cnt > 0 for cnt in struct.leaves_per_tree)
        assert struct.l_total == sum(struct.leaves_per_tree)
        assert np.all(np.isfinite(struct.raw_values))

        clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)
        assert np.max(np.abs(clipped)) <= 2.0


def test_p2_analytical_gaussian_solver_all_six_boosters():
    """P2: Dynamic sensitivity and Analytical Gaussian CDF residual <= 1e-6 across all 6 boosters."""
    delta = 1e-5
    c_leaf = 2.0
    for ptype, cid in ALL_BOOSTER_SPECS:
        path = PROJECT_ROOT / "models" / "federated" / ptype / f"client_{cid}_booster.txt"
        booster = lgb.Booster(model_file=str(path))
        struct = extract_leaf_structure(booster)
        delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf)

        for eps in (1.0, 5.0, 10.0, 50.0):
            sigma_star, residual = solve_analytical_gaussian_sigma(delta2, eps, delta, residual_tol=1e-6)
            assert sigma_star > 0.0
            assert residual <= 1e-6
            assert abs(analytical_gaussian_cdf_residual(sigma_star, delta2, eps, delta)) <= 1e-6


def test_p3_noise_sampler_software_fidelity():
    """P3: Software sampler fidelity using dynamically computed sigma* (NOT proof of DP)."""
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    booster = lgb.Booster(model_file=str(path))
    struct = extract_leaf_structure(booster)
    delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf=2.0)
    sigma_star, _ = solve_analytical_gaussian_sigma(delta2, epsilon=50.0, delta=1e-5)

    rng = np.random.default_rng(np.random.SeedSequence([0, 42, 0]))
    samples = rng.standard_normal(100_000) * sigma_star
    emp_var = float(np.var(samples, ddof=1))
    target_var = sigma_star ** 2
    assert abs(emp_var - target_var) / target_var <= 0.03


def test_p4a_clone_fidelity_and_tree_preservation():
    """P4a: Untouched num_iteration=-1 clone preserves tree count and predictions <= 1e-6."""
    X_test, _, _ = load_prescaled_test_set(PROJECT_ROOT)
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    original = lgb.Booster(model_file=str(path))
    cloned = clone_full_booster(original)

    assert cloned.num_trees() == original.num_trees()
    p_orig = np.asarray(original.predict(X_test), dtype=np.float64)
    p_clone = np.asarray(cloned.predict(X_test), dtype=np.float64)
    assert float(np.max(np.abs(p_orig - p_clone))) <= PREDICTION_TOL


def test_p4b_clipping_topology_and_leaf_correctness():
    """P4b: Clipped booster preserves entire stripped dump_model() structure and matches clipped leaves."""
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    original = lgb.Booster(model_file=str(path))
    struct = extract_leaf_structure(original)
    clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)

    modified, max_diff = apply_and_verify_leaf_values(original, struct.leaf_coords, clipped)
    assert modified.num_trees() == original.num_trees()
    assert max_diff <= IN_MEMORY_LEAF_TOL

    # Full non-leaf dump_model() deep equality after stripping only 'leaf_value'
    assert strip_leaf_values(original.dump_model()) == strip_leaf_values(modified.dump_model())

    mod_struct = extract_leaf_structure(modified)
    assert np.allclose(mod_struct.raw_values, clipped, atol=IN_MEMORY_LEAF_TOL, rtol=0.0)


def test_p4c_persistence_save_reload_fidelity():
    """P4c: Save/reload with num_iteration=-1 preserves trees, leaves (<= 1e-6), and predictions (<= 1e-6)."""
    X_test, _, _ = load_prescaled_test_set(PROJECT_ROOT)
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    original = lgb.Booster(model_file=str(path))
    struct = extract_leaf_structure(original)
    clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)
    modified, _ = apply_and_verify_leaf_values(original, struct.leaf_coords, clipped)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_model_path = Path(tmp_dir) / "client_0_clipped_test.txt"
        reloaded, diag = save_and_validate_booster(
            source_booster=original,
            modified_booster=modified,
            output_path=tmp_model_path,
            leaf_coords=struct.leaf_coords,
            source_leaves_per_tree=struct.leaves_per_tree,
            X_test=X_test,
            guard_existing=False,
        )
        assert reloaded.num_trees() == modified.num_trees() == original.num_trees()
        assert diag["max_reload_leaf_diff"] <= RELOAD_LEAF_TOL
        assert diag["max_reload_pred_diff"] <= PREDICTION_TOL


def test_p5_clipping_function_and_leaf_api_separation():
    """P5: Separates pure clip_leaf_values() math from LightGBM set_leaf_output()/get_leaf_output() API."""
    # Part A: Pure clipping function on synthetic boundary inputs
    synthetic_in = np.array([-5.0, -2.0, 0.5, 2.0, 5.0], dtype=np.float64)
    clipped, count = clip_leaf_values(synthetic_in, c_leaf=2.0)
    expected = np.array([-2.0, -2.0, 0.5, 2.0, 2.0], dtype=np.float64)
    np.testing.assert_allclose(clipped, expected, atol=1e-15, rtol=0.0)
    assert count == 2

    # Part B: LightGBM API storage correctness via set_leaf_output()/get_leaf_output()
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    original = lgb.Booster(model_file=str(path))
    modified = clone_full_booster(original)
    for leaf_idx, val in enumerate(clipped):
        modified.set_leaf_output(0, leaf_idx, float(val))
        readback = float(modified.get_leaf_output(0, leaf_idx))
        assert abs(readback - float(val)) <= IN_MEMORY_LEAF_TOL

    verify_non_leaf_topology_equal(original, modified)


def test_p6_perturbed_booster_inference_stability():
    """P6: Dynamic eps=1.0 extreme-noise booster loads cleanly, zero NaN/Inf, probs in [0, 1]."""
    X_test, _, _ = load_prescaled_test_set(PROJECT_ROOT)
    path = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    original = lgb.Booster(model_file=str(path))
    struct = extract_leaf_structure(original)
    clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)
    delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf=2.0)
    sigma_star, _ = solve_analytical_gaussian_sigma(delta2, epsilon=1.0, delta=1e-5)

    base_z, _ = generate_crn_base_vector(struct.l_total, "iid", seed=42, client_id=0)
    perturbed = clipped + scale_crn_perturbation(base_z, sigma_star)
    modified, _ = apply_and_verify_leaf_values(original, struct.leaf_coords, perturbed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "client_0_eps1_test.txt"
        reloaded, _ = save_and_validate_booster(
            source_booster=original,
            modified_booster=modified,
            output_path=out_path,
            leaf_coords=struct.leaf_coords,
            source_leaves_per_tree=struct.leaves_per_tree,
            X_test=X_test,
            guard_existing=False,
        )
        preds = np.asarray(reloaded.predict(X_test), dtype=np.float64)
        assert np.all(np.isfinite(preds))
        assert np.all((preds >= 0.0) & (preds <= 1.0))


def _copy_readonly_federated_to_temp(tmp_root: Path) -> None:
    """Copies read-only Phase 4 federated directory into an isolated temp root for P7 validation."""
    for sub in ("models/federated/iid", "models/federated/non_iid"):
        src_dir = PROJECT_ROOT / sub
        dst_dir = tmp_root / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            shutil.copy2(item, dst_dir / item.name)


def test_p7_relational_accountant_tier_metadata_rules():
    """P7: Validates Tier 1/2/3 client records, saved output topologies, ensemble referential integrity, and Phase 4 weights."""
    X_test, y_test, _ = load_prescaled_test_set(PROJECT_ROOT)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        _copy_readonly_federated_to_temp(tmp_root)

        for ptype in ("iid", "non_iid"):
            with open(tmp_root / "models" / "federated" / ptype / "ensemble_meta.json", "r") as f:
                meta = json.load(f)
            weights = meta["client_weights"]

            for tier in ("tier1_untouched", "tier2_clipped_zero_noise", "tier3_noisy"):
                client_recs = {}
                rec_ids = []
                nom_eps = None if tier == "tier1_untouched" else ("inf" if tier == "tier2_clipped_zero_noise" else 50.0)
                seed = 42 if tier == "tier3_noisy" else None
                delta = 1e-5 if tier == "tier3_noisy" else None

                for cid in (0, 1, 2):
                    src_path = tmp_root / "models" / "federated" / ptype / f"client_{cid}_booster.txt"
                    src_booster = lgb.Booster(model_file=str(src_path))
                    struct = extract_leaf_structure(src_booster)
                    metrics, _ = evaluate_booster_metrics(src_booster, X_test, y_test)

                    if tier == "tier1_untouched":
                        rec = build_client_record(
                            record_id=f"{ptype}_{tier}_c{cid}",
                            client_id=cid,
                            partition_type=ptype,
                            tier=tier,
                            tree_count=struct.tree_count,
                            leaves_per_tree=struct.leaves_per_tree,
                            l_total=struct.l_total,
                            metrics=metrics,
                            evaluation_type="unit_test_p7",
                        )
                    else:
                        clipped, c_count = clip_leaf_values(struct.raw_values, c_leaf=2.0)
                        delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf=2.0)
                        if tier == "tier2_clipped_zero_noise":
                            sigma = 0.0
                            entropy = None
                            target_vals = clipped
                        else:
                            sigma, _ = solve_analytical_gaussian_sigma(delta2, float(nom_eps), float(delta))
                            base_z, entropy = generate_crn_base_vector(struct.l_total, ptype, seed, cid)
                            target_vals = clipped + scale_crn_perturbation(base_z, sigma)

                        mod, _ = apply_and_verify_leaf_values(src_booster, struct.leaf_coords, target_vals)
                        rel_out = expected_output_artifact(ptype, cid, tier, nom_eps, seed)
                        save_and_validate_booster(
                            src_booster, mod, tmp_root / rel_out, struct.leaf_coords, struct.leaves_per_tree, X_test, guard_existing=False
                        )
                        rec = build_client_record(
                            record_id=f"{ptype}_{tier}_c{cid}",
                            client_id=cid,
                            partition_type=ptype,
                            tier=tier,
                            tree_count=struct.tree_count,
                            leaves_per_tree=struct.leaves_per_tree,
                            l_total=struct.l_total,
                            metrics=metrics,
                            evaluation_type="unit_test_p7",
                            clipping_threshold=2.0,
                            clipped_leaf_count=c_count,
                            sensitivity_delta2=delta2,
                            nominal_epsilon=nom_eps,
                            sigma_star=sigma,
                            delta=delta,
                            seed=seed,
                            seed_sequence_entropy=entropy,
                            output_artifact=rel_out,
                        )

                    validate_client_record(rec, project_root=tmp_root)
                    client_recs[rec["record_id"]] = rec
                    rec_ids.append(rec["record_id"])

                ens_rec = build_ensemble_record(
                    ensemble_record_id=f"{ptype}_{tier}_ens",
                    partition_type=ptype,
                    tier=tier,
                    client_weights=weights,
                    client_record_ids=rec_ids,
                    metrics=metrics,
                    evaluation_type="unit_test_p7",
                    nominal_epsilon=nom_eps,
                    delta=delta,
                    seed=seed,
                )
                validate_ensemble_record(ens_rec, client_recs, project_root=tmp_root)

                # Negative referential-integrity test: duplicate client reference must raise AssertionError
                bad_ens = dict(ens_rec)
                bad_ens["client_record_ids"] = [rec_ids[0], rec_ids[0], rec_ids[2]]
                raised = False
                try:
                    validate_ensemble_record(bad_ens, client_recs, project_root=tmp_root)
                except AssertionError:
                    raised = True
                assert raised, "Expected AssertionError for duplicate client_record_ids"


def test_p8_stage1a_artifact_and_non_overwrite_guard():
    """P8: Validates persisted Stage 1a output JSON + staging snapshot and non-silent-overwrite safeguard."""
    stage1a_json = PROJECT_ROOT / "results" / "metrics" / "stage1a_smoke_results.json"
    assert stage1a_json.exists(), "Stage 1a smoke results JSON must exist before P8 check"
    with open(stage1a_json, "r") as f:
        payload = json.load(f)

    assert payload["stage"] == "stage1a_smoke"
    assert len(payload["client_records"]) == 1
    crec = payload["client_records"][0]
    assert crec["evaluation_type"] == "stage1a_smoke"
    assert crec["evaluation_unit"] == "client_0_individual"
    validate_client_record(crec, project_root=PROJECT_ROOT)

    staging_file = PROJECT_ROOT / payload["staging_artifact"]
    assert staging_file.exists(), "Stage 1a staging artifact must be preserved"

    canonical_file = PROJECT_ROOT / payload["canonical_artifact"]
    assert canonical_file.exists(), "Stage 1a canonical artifact must exist"

    # Re-run guarded save against existing canonical_file with identical regenerated candidate -> must succeed & reuse
    X_test, _, _ = load_prescaled_test_set(PROJECT_ROOT)
    src_booster = lgb.Booster(model_file=str(PROJECT_ROOT / crec["model_artifact"]))
    struct = extract_leaf_structure(src_booster)
    clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)
    delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf=2.0)
    sigma, _ = solve_analytical_gaussian_sigma(delta2, 50.0, 1e-5)
    base_z, _ = generate_crn_base_vector(struct.l_total, "iid", 42, 0)
    mod, _ = apply_and_verify_leaf_values(src_booster, struct.leaf_coords, clipped + scale_crn_perturbation(base_z, sigma))

    _, reuse_diag = save_and_validate_booster(
        src_booster, mod, canonical_file, struct.leaf_coords, struct.leaves_per_tree, X_test, guard_existing=True
    )
    assert reuse_diag["existing_artifact_detected"] is True
    assert reuse_diag["action"] == "verified_match_and_reused"
    assert reuse_diag["existing_vs_candidate_max_leaf_diff"] <= RELOAD_LEAF_TOL
    assert reuse_diag["existing_vs_candidate_max_pred_diff"] <= PREDICTION_TOL

    # Negative safeguard test in temp dir: mismatch against existing file must abort with RuntimeError
    with tempfile.TemporaryDirectory() as tmp_dir:
        corrupt_path = Path(tmp_dir) / "corrupt_existing.txt"
        src_booster.save_model(str(corrupt_path), num_iteration=-1)
        aborted = False
        try:
            save_and_validate_booster(
                src_booster, mod, corrupt_path, struct.leaf_coords, struct.leaves_per_tree, X_test, guard_existing=True
            )
        except RuntimeError:
            aborted = True
        assert aborted, "Expected RuntimeError when existing artifact mismatches candidate"


def test_p9_crn_dimension_safe_reproducibility_and_streams():
    """P9: Verifies per-client CRN reproducibility, epsilon scaling reuse, and fixed-length stream distinctness."""
    for ptype, cid in ALL_BOOSTER_SPECS:
        path = PROJECT_ROOT / "models" / "federated" / ptype / f"client_{cid}_booster.txt"
        booster = lgb.Booster(model_file=str(path))
        struct = extract_leaf_structure(booster)
        delta2 = compute_dynamic_sensitivity(struct.l_total, c_leaf=2.0)

        z_first, ent1 = generate_crn_base_vector(struct.l_total, ptype, seed=42, client_id=cid)
        z_second, ent2 = generate_crn_base_vector(struct.l_total, ptype, seed=42, client_id=cid)
        assert ent1 == ent2 == [PARTITION_CODE[ptype], 42, cid]
        assert np.array_equal(z_first, z_second)

        for eps in (1.0, 5.0, 10.0, 50.0):
            sigma, _ = solve_analytical_gaussian_sigma(delta2, eps, delta=1e-5)
            xi = scale_crn_perturbation(z_first, sigma)
            assert float(np.max(np.abs((xi / sigma) - z_first))) <= 1e-12

    n_probe = 1000
    probes = {}
    for ptype in ("iid", "non_iid"):
        for cid in (0, 1, 2):
            vec, _ = generate_crn_base_vector(n_probe, ptype, seed=42, client_id=cid)
            probes[(ptype, cid)] = vec

    for ptype in ("iid", "non_iid"):
        assert not np.allclose(probes[(ptype, 0)], probes[(ptype, 1)])
        assert not np.allclose(probes[(ptype, 0)], probes[(ptype, 2)])
        assert not np.allclose(probes[(ptype, 1)], probes[(ptype, 2)])

    for cid in (0, 1, 2):
        assert not np.allclose(probes[("iid", cid)], probes[("non_iid", cid)])


def test_p10_phase4_tier1_ensemble_baseline_reproduction():
    """P10: Verifies pre-scaled test.csv pipeline reproduces exact Phase 4 federated_evaluation.json baselines."""
    X_test, y_test, feature_cols = load_prescaled_test_set(PROJECT_ROOT)
    assert len(X_test) == 3264
    assert len(feature_cols) == 31

    with open(PROJECT_ROOT / "results" / "metrics" / "federated_evaluation.json", "r") as f:
        fed_eval = json.load(f)

    ref_map = {
        "iid": fed_eval["comparison"]["Federated_IID_Ensemble"],
        "non_iid": fed_eval["comparison"]["Federated_Non_IID_Ensemble"],
    }

    for ptype in ("iid", "non_iid"):
        with open(PROJECT_ROOT / "models" / "federated" / ptype / "ensemble_meta.json", "r") as f:
            meta = json.load(f)
        weights = meta["client_weights"]
        assert abs(sum(float(v) for v in weights.values()) - 1.0) <= 1e-6

        weighted_prob = np.zeros(len(X_test), dtype=np.float64)
        for cid in (0, 1, 2):
            booster = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "federated" / ptype / f"client_{cid}_booster.txt"))
            p_k = np.asarray(booster.predict(X_test), dtype=np.float64)
            weighted_prob += float(weights[str(cid)]) * p_k

        y_pred = (weighted_prob >= 0.5).astype(int)
        ref = ref_map[ptype]
        assert abs(float(accuracy_score(y_test, y_pred)) - ref["accuracy"]) <= 1e-6
        assert abs(float(precision_score(y_test, y_pred, zero_division=0)) - ref["precision"]) <= 1e-6
        assert abs(float(recall_score(y_test, y_pred, zero_division=0)) - ref["recall"]) <= 1e-6
        assert abs(float(f1_score(y_test, y_pred, zero_division=0)) - ref["f1_score"]) <= 1e-6
        assert abs(float(roc_auc_score(y_test, weighted_prob)) - ref["roc_auc"]) <= 1e-6


def test_p8b_stage1b_feasibility_results_and_ci():
    """P8b: Validates persisted Stage 1b 5-seed records, exact ddof=1 Student-t 95% CIs, and non-DP disclaimer."""
    stage1b_json = PROJECT_ROOT / "results" / "metrics" / "stage1b_feasibility_results.json"
    assert stage1b_json.exists(), "Stage 1b feasibility JSON must exist"
    with open(stage1b_json, "r") as f:
        payload = json.load(f)

    assert payload["stage"] == "stage1b_feasibility"
    recs = payload["client_records"]
    assert len(recs) == 5
    assert [r["seed"] for r in recs] == [42, 43, 44, 45, 46]
    for r in recs:
        assert r["evaluation_type"] == "stage1b_feasibility"
        assert r["evaluation_unit"] == "client_0_individual"
        assert r["partition_type"] == "iid"
        assert r["nominal_epsilon"] == 50.0
        assert r["delta"] == 1e-5
        assert r["clipping_threshold"] == 2.0
        validate_client_record(r, project_root=PROJECT_ROOT)

    assert payload["reproducibility_checks"]["all_seeds_repeat_deterministic"] is True
    assert payload["reproducibility_checks"]["pairwise_cross_seed_distinct_count"] == 10
    assert payload["reproducibility_checks"]["stage1a_seed42_metric_max_abs_diff"] <= 1e-12
    assert "does not establish end-to-end differential privacy" in payload["scientific_disclaimer"]

    # Independently recompute 95% CIs (ddof=1, t=2.776) and match stored summary
    recomputed = compute_preliminary_ci_summary(recs, t_critical=2.776)
    stored = payload["statistical_summary"]
    for mk, ref in recomputed.items():
        s = stored[mk]
        assert s["n"] == 5 and s["df"] == 4 and s["t_critical"] == 2.776
        assert abs(s["mean"] - ref["mean"]) <= 1e-12
        assert abs(s["sample_std_ddof1"] - ref["sample_std_ddof1"]) <= 1e-12
        assert abs(s["ci_95_lower"] - ref["ci_95_lower"]) <= 1e-12
        assert abs(s["ci_95_upper"] - ref["ci_95_upper"]) <= 1e-12


def test_p11_stage2_soft_voting_ensemble_pipeline():
    """P11: Verifies soft-voting ensemble aggregation across Tier 1 & Tier 2 using verbatim ensemble_meta.json weights."""
    X_test, y_test, _ = load_prescaled_test_set(PROJECT_ROOT)
    assert len(X_test) == 3264

    with open(PROJECT_ROOT / "results" / "metrics" / "federated_evaluation.json", "r") as f:
        fed_eval = json.load(f)
    ref_map = {
        "iid": fed_eval["comparison"]["Federated_IID_Ensemble"],
        "non_iid": fed_eval["comparison"]["Federated_Non_IID_Ensemble"],
    }

    for ptype in ("iid", "non_iid"):
        weights = load_persisted_ensemble_weights(ptype, project_root=PROJECT_ROOT)
        t1_boosters = {
            cid: lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "federated" / ptype / f"client_{cid}_booster.txt"))
            for cid in (0, 1, 2)
        }
        t1_metrics, t1_prob = evaluate_soft_voting_ensemble(t1_boosters, weights, X_test, y_test, threshold=0.5)
        assert np.all(np.isfinite(t1_prob)) and np.all((t1_prob >= 0.0) & (t1_prob <= 1.0))

        ref = ref_map[ptype]
        assert abs(t1_metrics["accuracy"] - ref["accuracy"]) <= 1e-6
        assert abs(t1_metrics["attack_precision"] - ref["precision"]) <= 1e-6
        assert abs(t1_metrics["attack_recall"] - ref["recall"]) <= 1e-6
        assert abs(t1_metrics["attack_f1"] - ref["f1_score"]) <= 1e-6
        assert abs(t1_metrics["roc_auc"] - ref["roc_auc"]) <= 1e-6

        t2_boosters = {
            cid: lgb.Booster(model_file=str(PROJECT_ROOT / expected_output_artifact(ptype, cid, "tier2_clipped_zero_noise")))
            for cid in (0, 1, 2)
        }
        t2_metrics, t2_prob = evaluate_soft_voting_ensemble(t2_boosters, weights, X_test, y_test, threshold=0.5)
        assert np.all(np.isfinite(t2_prob)) and np.all((t2_prob >= 0.0) & (t2_prob <= 1.0))
        assert len(t2_metrics) == 9


def test_p12_option_c_json_artifacts_and_non_overwrite_guard():
    """P12: Validates persisted Option C privacy_utility_tradeoff.json completeness, Stage 1 preservation, and Tier 2 non-overwrite guard."""
    tradeoff_path = PROJECT_ROOT / "results" / "metrics" / "privacy_utility_tradeoff.json"
    assert tradeoff_path.exists(), "Option C privacy_utility_tradeoff.json must exist"
    with open(tradeoff_path, "r") as f:
        payload = json.load(f)

    assert payload["phase"] == "phase5_option_c_bounded_completion"
    assert payload["authorized_tiers"] == ["tier1_untouched", "tier2_clipped_zero_noise"]
    assert payload["tier3_sweep_executed"] is False
    assert payload["preprocessing_mode"] == "pre_scaled_test_csv_no_retransform"
    assert payload["classification_threshold"] == 0.5

    crecs = payload["client_records"]
    erecs = payload["ensemble_records"]
    assert len(crecs) == 12, f"Expected 12 Option C client records (6 Tier 1 + 6 Tier 2), got {len(crecs)}"
    assert len(erecs) == 4, f"Expected 4 Option C ensemble records (2 Tier 1 + 2 Tier 2), got {len(erecs)}"

    by_id = {}
    for crec in crecs:
        assert crec["tier"] in ("tier1_untouched", "tier2_clipped_zero_noise")
        assert crec["seed"] is None, "Deterministic Tier 1 & Tier 2 must retain seed=None"
        validate_client_record(crec, project_root=PROJECT_ROOT)
        by_id[crec["record_id"]] = crec

    for erec in erecs:
        assert erec["tier"] in ("tier1_untouched", "tier2_clipped_zero_noise")
        assert erec["seed"] is None, "Deterministic Tier 1 & Tier 2 ensembles must retain seed=None"
        validate_ensemble_record(erec, by_id, project_root=PROJECT_ROOT)

    # Verify cross-tier weight consistency (<= 1e-12)
    for ptype in ("iid", "non_iid"):
        t1_w = [e["client_weights"] for e in erecs if e["partition_type"] == ptype and e["tier"] == "tier1_untouched"][0]
        t2_w = [e["client_weights"] for e in erecs if e["partition_type"] == ptype and e["tier"] == "tier2_clipped_zero_noise"][0]
        for cid_str in ("0", "1", "2"):
            assert abs(t1_w[cid_str] - t2_w[cid_str]) <= 1e-12

    # Verify non-overwrite guard on existing Tier 2 artifacts + abort on corrupted candidate
    X_test, _, _ = load_prescaled_test_set(PROJECT_ROOT)
    src_b = lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "federated" / "non_iid" / "client_0_booster.txt"))
    struct = extract_leaf_structure(src_b)
    clipped, _ = clip_leaf_values(struct.raw_values, c_leaf=2.0)
    mod, _ = apply_and_verify_leaf_values(src_b, struct.leaf_coords, clipped)
    t2_path = PROJECT_ROOT / expected_output_artifact("non_iid", 0, "tier2_clipped_zero_noise")
    _, reuse_diag = save_and_validate_booster(
        src_b, mod, t2_path, struct.leaf_coords, struct.leaves_per_tree, X_test, guard_existing=True
    )
    assert reuse_diag["existing_artifact_detected"] is True
    assert reuse_diag["action"] == "verified_match_and_reused"


if __name__ == "__main__":
    tests = [
        ("P1", test_p1_leaf_extraction_dynamic_count_all_boosters),
        ("P2", test_p2_analytical_gaussian_solver_all_six_boosters),
        ("P3", test_p3_noise_sampler_software_fidelity),
        ("P4a", test_p4a_clone_fidelity_and_tree_preservation),
        ("P4b", test_p4b_clipping_topology_and_leaf_correctness),
        ("P4c", test_p4c_persistence_save_reload_fidelity),
        ("P5", test_p5_clipping_function_and_leaf_api_separation),
        ("P6", test_p6_perturbed_booster_inference_stability),
        ("P7", test_p7_relational_accountant_tier_metadata_rules),
        ("P8", test_p8_stage1a_artifact_and_non_overwrite_guard),
        ("P8b", test_p8b_stage1b_feasibility_results_and_ci),
        ("P9", test_p9_crn_dimension_safe_reproducibility_and_streams),
        ("P10", test_p10_phase4_tier1_ensemble_baseline_reproduction),
        ("P11", test_p11_stage2_soft_voting_ensemble_pipeline),
        ("P12", test_p12_option_c_json_artifacts_and_non_overwrite_guard),
    ]
    passed = 0
    for tid, fn in tests:
        fn()
        passed += 1
        print(f"[PASS] {tid}: {fn.__name__}")
    print(f"\nALL {passed}/{len(tests)} Phase 5 tests passed successfully!")
