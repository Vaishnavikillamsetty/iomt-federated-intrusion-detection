# Phase 5 Test Strategy & Privacy Validation Protocol (v8)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v8)  
**Date:** December 2, 2026  
**Status:** P5 Split (Pure Clipping vs. LightGBM API), Dimension-Safe Partition-Specific CRN (P9), Exact Pre-Scaled P10 Pipeline, Unified Tolerances — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v6 | API corrected (`set_leaf_output`); P1 across 6 boosters; P2 dynamic; P4 save/reload; CI formula. |
| v7 | `num_iteration=-1`; P4 split (P4a/P4b/P4c); P2 across all 6 boosters; P3/P6 dynamic $\sigma^*$; `SeedSequence`; P10 added; Wilcoxon $p_{\min}=0.0625$ noted. |
| **v8** | **Updated P5 to test clipping function separately from `set_leaf_output()`; updated P7 to validate relational `client_records` + `ensemble_records` schema; updated P9 for dimension-safe CRN checks across differing `L_total` and partition-specific streams; updated P10 with verified non-double-scaled `test.csv` pipeline; standardized all numerical tolerances across P4a–P10.** |

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy or Record-Level Sensitivity:** Tests verify software correctness only. Actual LightGBM tree structures and scaling parameters are data-dependent.
> 2. **CANNOT Prove Statistical Independence via Finite Vector Checks:** Comparing finite vectors verifies deterministic reproducibility and stream distinctness across seeds/clients, **not** mathematical independence.
> 3. **NO Predetermined Utility Thresholds:** No test asserts F1, accuracy, recall, or AUC superiority or monotonicity across $\epsilon$.

---

## 2. Standardized Numerical Tolerances

| Check Type | Exact Standardized Tolerance |
|:---|:---:|
| In-memory `set_leaf_output()` / `get_leaf_output()` | `<= 1e-12` |
| In-memory modified vs. disk-reloaded leaf outputs | `<= 1e-6` |
| In-memory modified vs. disk-reloaded predictions (and untouched clone vs. original) | `<= 1e-6` |
| Analytical Gaussian solver CDF residual (`|f(sigma*) - delta|`) | `<= 1e-6` |
| CRN normalized perturbation reuse (`xi / sigma* - Z`) | `<= 1e-12` |
| Phase 4 weight sum (`sum(w) - 1.0`) & Tier 1 baseline metric match | `<= 1e-6` |

---

## 3. Partition-Specific CRN & 5-Seed Statistical Power

- **Generator:** `rng = np.random.default_rng(np.random.SeedSequence([partition_code, seed, client_id]))`, where `{"iid": 0, "non_iid": 1}` (never `numpy.random.seed()`).
- **Stream Policy:** IID and Non-IID use **separate partition-specific CRN streams** because their boosters have distinct data-dependent topologies and potentially distinct `L_total`. Within each `(partition_type, seed, client_id)`, $\mathbf{Z}$ is reused across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$.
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
| **P4c** | `test_p4c_persistence_save_reload_fidelity` | `privacy/privacy_evaluator.py` | Save `modified` via `save_model(tmp_path, num_iteration=-1)`, reload via `reloaded = lgb.Booster(model_file=tmp_path)`. Assert: (a) `reloaded.num_trees() == modified.num_trees() == original.num_trees()`; (b) every leaf via `reloaded.get_leaf_output()` matches `modified` within `<= 1e-6`; (c) predictions match across all 3,264 test samples within `max(abs(p_in_mem - p_reloaded)) <= 1e-6`. |
| **P5** | `test_clipping_function_and_leaf_api_separation` | `privacy/clipping.py` + LightGBM API | **Part A (Clipping-function correctness):** Call `clip_leaf_values([-5.0, -2.0, 0.5, 2.0, 5.0], c_leaf=2.0)` directly and assert exact result `[-2.0, -2.0, 0.5, 2.0, 2.0]`. **Part B (LightGBM API storage correctness):** On a `num_iteration=-1` clone of Client 0 (IID), pass those resulting clipped values to `modified.set_leaf_output(0, leaf_idx, val)` on the first five leaves of tree 0, read back via `modified.get_leaf_output(0, leaf_idx)` asserting `<= 1e-12`, verify tree count is unchanged, and verify full non-leaf `dump_model()` structure matches original. *Explicitly notes `set_leaf_output()` stores raw numbers and does not perform clipping itself.* |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` + `privacy/privacy_evaluator.py` | Dynamically extract `L_total`, $\Delta_2$, and $\sigma^*$ at $\epsilon = 1.0$, $\delta = 10^{-5}$ for Client 0 (IID) (no hardcoded `1017.57`). Apply CRN noise from `SeedSequence([0, 42, 0])` + `default_rng`, save with `num_iteration=-1`, reload, assert equal tree count, zero NaN/Inf, and $0.0 \le p_i \le 1.0$ across all 3,264 test samples. *No utility threshold assertions.* |
| **P7** | `test_relational_accountant_client_and_ensemble_metadata` | `privacy/conditional_accountant.py` | Validate both record tiers: **(a) Client record:** verify per-client dynamic `leaves_per_tree`, `l_total = sum(leaves_per_tree)`, `sensitivity_delta2`, `sigma_star`, `num_iteration_export == -1`, `seed_sequence_entropy == [0, 42, 0]`, `model_artifact == "models/federated/iid/client_0_booster.txt"`, `preprocessing_mode == "pre_scaled_test_csv_no_retransform"`, `crn_note`, and `scope_disclaimer`. **(b) Ensemble record:** verify an `ensemble_records` entry contains **no** singular `tree_count`, `l_total`, `sensitivity_delta2`, or `sigma_star` scalar fields, and instead stores `client_weights`, `ensemble_weights_source`, and `client_record_ids` (length 3 referencing the three individual `client_records`). |
| **P8** | `test_stage1a_smoke_pipeline_execution` | `privacy/privacy_evaluator.py` | Execute Stage 1a one-seed smoke test (Client 0 IID, seed `42`, $\epsilon = 50.0$, `"client_0_individual"`). Verify schema-valid `client_records` output, finite metrics, tree-count invariance, and zero utility threshold assertions. |
| **P9** | `test_crn_dimension_safe_reproducibility_and_streams` | `privacy/differential_privacy.py` | **Dimension-safe design (supports differing `L_total` across clients):** **(a) Per-client reproducibility & $\epsilon$ reuse:** For each client $k \in \{0, 1, 2\}$ (both IID & Non-IID) using its own dynamic `L_total_k` (never assuming equal lengths across clients), verify `SeedSequence([p_code, 42, k])` + `default_rng` reproduces bit-for-bit identical vectors across repeated calls (`np.array_equal`), and verify `max(abs(xi_eps / sigma_star(eps) - Z)) <= 1e-12` across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$. **(b) Dimension-safe cross-client & cross-partition stream distinctness:** Draw a **fixed common-length probe vector** (`n_probe = 1000`) from fresh `default_rng(SeedSequence([p_code, 42, k]))` instances for each `(p_code, k)` pair, and assert pairwise non-equality (`not np.allclose(...)`) across clients `k=0,1,2` within IID, across clients within Non-IID, and between IID (`p_code=0`) vs. Non-IID (`p_code=1`) for the same `(seed, client_id)`. *Never directly compares incompatible-length booster arrays and never claims finite vector checks prove statistical independence.* |
| **P10** | `test_phase4_tier1_ensemble_baseline_reproduction` | `privacy/privacy_evaluator.py` | Verify exact Phase 4 pipeline without double scaling: (a) load `dataset/processed/test.csv` (assert 3,264 rows) and **verify feature columns are already standardized** without applying `preprocessor.joblib` (`scaler.transform()`); (b) slice `df_test[feature_columns]` using exact 31-feature order from `dataset/processed/feature_names.json`; (c) load untouched `.txt` boosters and exact weights from `models/federated/{iid,non_iid}/ensemble_meta.json` (assert weight sum within `1e-6` of `1.0`); (d) evaluate $P_{\text{global}} = \sum w_k P_k$ with `0.5` threshold; (e) assert Tier 1 ensemble metrics match `results/metrics/federated_evaluation.json` (`IID` & `Non-IID`) within `<= 1e-6`. |

---

## 5. Explicitly Withdrawn Tests & Artifact Integrity Rules

- **Withdrawn:** `test_parallel_composition_accounting` (invalidated by central `StandardScaler` coupling).
- **Read-Only Phase 3/4 Artifacts:** `models/baseline/*`, `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`, `models/federated/{iid,non_iid}/ensemble_meta.json`, `dataset/processed/*`, `results/metrics/federated_evaluation.json`.
- **Phase 5 New Outputs:** `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt`, `results/metrics/privacy_utility_tradeoff.json`, `results/figures/privacy_utility_tradeoff.png`.
- **Stop Rule:** No implementation code or test execution occurs until v8/v9 documents are explicitly approved.
