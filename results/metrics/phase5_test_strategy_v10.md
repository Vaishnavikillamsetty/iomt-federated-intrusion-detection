# Phase 5 Test Strategy & Privacy Validation Protocol (v10)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v10)  
**Date:** December 2, 2026  
**Status:** Closed Three Remaining P7 Gaps (Dynamic Path Checks, `clipped_leaf_count`/`output_artifact` Validation, Full Tier 1/2/3 Ensemble Referential Validation) — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v8 | P5 split (clipping vs. LightGBM API); P7 relational `client_records` + `ensemble_records`; P9 dimension-safe CRN; P10 pre-scaled `test.csv`; standardized tolerances. |
| v9 | Corrected prediction tolerance rationale (`<= 1e-6` independent empirical check); updated P7 to validate explicit Tier 1/2/3 null/zero metadata rules. |
| **v10** | **Closed P7 gaps: derived expected `model_artifact` dynamically from `partition_type`/`client_id` (removed hardcoded `iid/client_0`); validated Tier 2/3 `clipped_leaf_count` against actual clipping operation and non-null expected `output_artifact` paths (Tier 1 `output_artifact` null); added complete Tier 1/2/3 `ensemble_records` rules (`nominal_epsilon`, `delta`, `seed`, `privacy_claim_status`) and `client_record_ids` foreign-key referential integrity checks.** |

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy or Record-Level Sensitivity:** Tests verify software correctness only. Actual LightGBM tree structures and scaling parameters are data-dependent.
> 2. **CANNOT Prove Statistical Independence via Finite Vector Checks:** Comparing finite vectors verifies deterministic reproducibility and stream distinctness across seeds/clients, **not** mathematical independence.
> 3. **Neither Tier 1 nor Tier 2 Provides Privacy:** Both are baseline/control evaluation references only.
> 4. **NO Predetermined Utility Thresholds:** No test asserts F1, accuracy, recall, or AUC superiority or monotonicity across $\epsilon$.

---

## 2. Standardized Numerical Tolerances

| Check Type | Exact Standardized Tolerance | Rationale |
|:---|:---:|:---|
| In-memory `set_leaf_output()` / `get_leaf_output()` | `<= 1e-12` | Direct IEEE-754 `float64` memory read/write inside LightGBM C++ structures. |
| In-memory modified vs. disk-reloaded leaf outputs | `<= 1e-6` | Decimal text formatting/parsing round-trip check across all leaves. |
| In-memory modified vs. disk-reloaded predictions (and untouched clone vs. original) | `<= 1e-6` | **Independent empirical acceptance criterion** verified across all 3,264 test samples (not mathematically implied by per-leaf tolerance, since margin errors across trees can accumulate). |
| Analytical Gaussian solver CDF residual (`|f(sigma*) - delta|`) | `<= 1e-6` | Root-finding accuracy for `scipy.optimize.brentq`. |
| CRN normalized perturbation reuse (`xi / sigma* - Z`) | `<= 1e-12` | Exact float64 scaling verification confirming reuse of `Z`. |
| Phase 4 weight sum (`sum(w) - 1.0`) & Tier 1 baseline metric match | `<= 1e-6` | Exact check of `ensemble_meta.json` weights and baseline reproduction. |

---

## 3. Partition-Specific CRN & 5-Seed Statistical Power

- **Tier 1 & Tier 2:** Deterministic (`seed = null`, `seed_sequence_entropy = null`); zero RNG calls.
- **Tier 3 Generator:** `rng = np.random.default_rng(np.random.SeedSequence([partition_code, seed, client_id]))`, where `{"iid": 0, "non_iid": 1}` (never `numpy.random.seed()`).
- **Stream Policy:** IID and Non-IID use **separate partition-specific CRN streams**. Within each `(partition_type, seed, client_id)`, $\mathbf{Z}$ is reused across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$.
- **Confidence Intervals ($M=5$, $df=4$, $t_{0.025, 4} = 2.776$):**
  $$\text{CI}_{95} = \left[\bar{X} - 2.776 \cdot \frac{s_X}{\sqrt{5}},\; \bar{X} + 2.776 \cdot \frac{s_X}{\sqrt{5}}\right]$$
- **Wilcoxon Power Limitation:** With 5 pairs, $p_{\min} = 2 \cdot (1/2)^5 = \mathbf{0.0625} > 0.05$; Wilcoxon cannot establish two-sided $\alpha = 0.05$ significance. All 5-seed findings are reported strictly as preliminary diagnostics.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

| ID | Function Name | Component | Exact Assertions & Acceptance Criteria |
|:---:|:---|:---|:---|
| **P1** | `test_leaf_extraction_dynamic_count_all_boosters` | `privacy/clipping.py` | Load all **six** `.txt` boosters (`models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`) via `lgb.Booster(model_file=path)`. For each: traverse `dump_model()["tree_info"]`, count leaves per tree individually, compute `L_total = sum(leaves_per_tree)` dynamically (no `T * L` or `4650` assumption), assert finite raw leaves, and assert `clip_leaf_values(..., c_leaf=2.0)` yields $\max |\tilde{v}_l| \le 2.0$. |
| **P2** | `test_analytical_gaussian_solver_all_six_boosters` | `privacy/differential_privacy.py` | For all **six** boosters (3 IID + 3 Non-IID): compute `L_total = sum(leaves_per_tree)` and `Delta_2 = 2 * C_leaf * sqrt(L_total)` separately per booster, solve $\sigma^*$ for $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, $\delta = 10^{-5}$, and assert CDF residual `<= 1e-6`. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Dynamically extract `L_total` and compute $\sigma^*(\Delta_2, \epsilon=50.0, \delta=10^{-5})$ for Client 0 (IID) without hardcoding $\sigma^*$. Instantiate `np.random.default_rng(np.random.SeedSequence([0, 42, 0]))`, draw 100,000 scaled samples, and assert empirical variance is within 3% of $(\sigma^*)^2$. *Software sampler check only.* |
| **P4a** | `test_p4a_clone_fidelity_and_tree_preservation` | `privacy/privacy_evaluator.py` | Load Client 0 (IID) `.txt` booster (`original`). Clone via `cloned = lgb.Booster(model_str=original.model_to_string(num_iteration=-1))`. Assert `cloned.num_trees() == original.num_trees()` and `max(abs(p_orig - p_clone)) <= 1e-6` across all 3,264 test samples. |
| **P4b** | `test_p4b_clipping_topology_and_leaf_correctness` | `privacy/clipping.py` + `privacy/privacy_evaluator.py` | Clone Client 0 (IID) with `num_iteration=-1`, apply clamped values via `set_leaf_output()`. Assert: (a) `modified.num_trees() == original.num_trees()`; (b) recursively strip **only** `"leaf_value"` from every leaf node in `original.dump_model()` and `modified.dump_model()`, and assert full deep equality of the entire remaining `dump_model()` dict; (c) verify leaf values via `get_leaf_output()` (`<= 1e-12`) and `dump_model()` equal the clamped values $\tilde{v}_l$. **Do NOT assert that clipped predictions equal original predictions.** |
| **P4c** | `test_p4c_persistence_save_reload_fidelity` | `privacy/privacy_evaluator.py` | Save `modified` via `save_model(tmp_path, num_iteration=-1)`, reload via `reloaded = lgb.Booster(model_file=tmp_path)`. Assert separately: (a) `reloaded.num_trees() == modified.num_trees() == original.num_trees()`; (b) **independent leaf check:** every leaf via `reloaded.get_leaf_output()` matches `modified` within `<= 1e-6`; (c) **independent empirical prediction check:** predictions match across all 3,264 test samples within `max(abs(p_in_mem - p_reloaded)) <= 1e-6`. |
| **P5** | `test_clipping_function_and_leaf_api_separation` | `privacy/clipping.py` + LightGBM API | **Part A (Clipping-function correctness):** Call `clip_leaf_values([-5.0, -2.0, 0.5, 2.0, 5.0], c_leaf=2.0)` directly and assert exact result `[-2.0, -2.0, 0.5, 2.0, 2.0]`. **Part B (LightGBM API storage correctness):** On a `num_iteration=-1` clone of Client 0 (IID), pass those resulting clipped values to `modified.set_leaf_output(0, leaf_idx, val)` on the first five leaves of tree 0, read back via `modified.get_leaf_output(0, leaf_idx)` asserting `<= 1e-12`, verify tree count is unchanged, and verify full non-leaf `dump_model()` structure matches original. *Explicitly notes `set_leaf_output()` stores raw numbers and does not perform clipping itself.* |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` + `privacy/privacy_evaluator.py` | Dynamically extract `L_total`, $\Delta_2$, and $\sigma^*$ at $\epsilon = 1.0$, $\delta = 10^{-5}$ for Client 0 (IID) (no hardcoded `1017.57`). Apply CRN noise from `SeedSequence([0, 42, 0])` + `default_rng`, save with `num_iteration=-1`, reload, assert equal tree count, zero NaN/Inf, and $0.0 \le p_i \le 1.0$ across all 3,264 test samples. *No utility threshold assertions.* |
| **P7** | `test_relational_accountant_tier_metadata_rules` | `privacy/conditional_accountant.py` | Validate complete client-record and ensemble-record rules across **all three tiers** (`tier1_untouched`, `tier2_clipped_zero_noise`, `tier3_noisy`) without hardcoding `iid/client_0`: **(a) Parametric artifact derivation for every client record:** assert `model_artifact == f"models/federated/{partition_type}/client_{client_id}_booster.txt"`. **(b) Tier 1 (`tier1_untouched`) client record:** assert `output_artifact is None`, `num_iteration_export is None`, `nominal_epsilon is None`, `sigma_star == 0.0`, `delta is None`, `clipping_threshold is None`, `clipped_leaf_count == 0`, `sensitivity_delta2 is None`, `seed is None`, `seed_sequence_entropy is None`, `privacy_claim_status == "none_baseline_only"`. **(c) Tier 2 (`tier2_clipped_zero_noise`) client record:** assert `output_artifact is not None` and equals `f"models/privacy/{partition_type}/client_{client_id}_epsinf_deterministic.txt"`, `num_iteration_export == -1`, `nominal_epsilon == "inf"`, `sigma_star == 0.0`, `delta is None`, `clipping_threshold == 2.0`, `clipped_leaf_count == actual_clipped_count` (validated against `clip_leaf_values`), `sensitivity_delta2` dynamically computed, `seed is None`, `seed_sequence_entropy is None`, `privacy_claim_status == "none_deterministic_control_only"`. **(d) Tier 3 (`tier3_noisy`) client record:** assert `output_artifact is not None` and equals `f"models/privacy/{partition_type}/client_{client_id}_eps{nominal_epsilon}_seed{seed}.txt"`, `num_iteration_export == -1`, finite `nominal_epsilon`, dynamically calculated `sigma_star > 0.0`, `delta == 1e-5`, `clipping_threshold == 2.0`, `clipped_leaf_count == actual_clipped_count`, dynamic `leaves_per_tree`/`l_total`/`sensitivity_delta2`, actual `seed` and `seed_sequence_entropy == [partition_code, seed, client_id]`, `privacy_claim_status == "none_nominal_calibration_only"`, plus `crn_note` and `scope_disclaimer`. **(e) Ensemble records (Tier 1, Tier 2, Tier 3):** assert **absence** of singular client fields (`tree_count`, `leaves_per_tree`, `l_total`, `sensitivity_delta2`, `sigma_star`, `seed_sequence_entropy`, `clipped_leaf_count`, `clipping_threshold`, `model_artifact`, `output_artifact`, `num_iteration_export`); assert `ensemble_weights_source == f"models/federated/{partition_type}/ensemble_meta.json"` and `client_weights`; validate Tier 1 (`nominal_epsilon is None`, `delta is None`, `seed is None`, `privacy_claim_status == "none_baseline_only"`), Tier 2 (`nominal_epsilon == "inf"`, `delta is None`, `seed is None`, `privacy_claim_status == "none_deterministic_control_only"`), and Tier 3 (finite `nominal_epsilon`, `delta == 1e-5`, actual `seed`, `privacy_claim_status == "none_nominal_calibration_only"`); validate **referential integrity**: every entry in `client_record_ids` (length 3) exists in `client_records` and links to a client record whose `partition_type`, `tier`, and `seed` match the parent ensemble record. |
| **P8** | `test_stage1a_smoke_pipeline_execution` | `privacy/privacy_evaluator.py` | Execute Stage 1a one-seed smoke test (Client 0 IID, seed `42`, $\epsilon = 50.0$, `"client_0_individual"`). Verify schema-valid `client_records` output, finite metrics, tree-count invariance, and zero utility threshold assertions. |
| **P9** | `test_crn_dimension_safe_reproducibility_and_streams` | `privacy/differential_privacy.py` | **Dimension-safe design (supports differing `L_total` across clients):** **(a) Per-client reproducibility & $\epsilon$ reuse:** For each client $k \in \{0, 1, 2\}$ (both IID & Non-IID) using its own dynamic `L_total_k`, verify `SeedSequence([p_code, 42, k])` + `default_rng` reproduces bit-for-bit identical vectors (`np.array_equal`), and verify `max(abs(xi_eps / sigma_star(eps) - Z)) <= 1e-12` across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$. **(b) Dimension-safe cross-client & cross-partition distinctness:** Draw a fixed common-length probe vector (`n_probe = 1000`) from fresh `default_rng(SeedSequence([p_code, 42, k]))` instances for each `(p_code, k)` pair, asserting pairwise non-equality (`not np.allclose(...)`) across clients within IID, across clients within Non-IID, and between IID (`p_code=0`) vs. Non-IID (`p_code=1`). *Never directly compares incompatible-length booster arrays and never claims finite vector checks prove statistical independence.* |
| **P10** | `test_phase4_tier1_ensemble_baseline_reproduction` | `privacy/privacy_evaluator.py` | Verify exact Phase 4 pipeline without double scaling: (a) load `dataset/processed/test.csv` (3,264 rows) without calling `preprocessor.joblib`'s `scaler.transform()`; (b) slice `df_test[feature_columns]` using exact 31-feature order from `dataset/processed/feature_names.json`; (c) load untouched `.txt` boosters and exact weights from `models/federated/{iid,non_iid}/ensemble_meta.json` (`abs(sum(w) - 1.0) <= 1e-6`); (d) evaluate $P_{\text{global}} = \sum w_k P_k$ with `0.5` threshold; (e) assert Tier 1 ensemble metrics match `results/metrics/federated_evaluation.json` within `<= 1e-6`. |

---

## 5. Explicitly Withdrawn Tests & Artifact Integrity Rules

- **Withdrawn:** `test_parallel_composition_accounting` (invalidated by central `StandardScaler` coupling).
- **Read-Only Phase 3/4 Artifacts:** `models/baseline/*`, `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`, `models/federated/{iid,non_iid}/ensemble_meta.json`, `dataset/processed/*`, `results/metrics/federated_evaluation.json`.
- **Phase 5 New Outputs:** `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt`, `models/privacy/{iid,non_iid}/client_{k}_epsinf_deterministic.txt`, `results/metrics/privacy_utility_tradeoff.json`, `results/figures/privacy_utility_tradeoff.png`.
- **Stop Rule:** No implementation code or test execution occurs until planning documents are explicitly approved.
