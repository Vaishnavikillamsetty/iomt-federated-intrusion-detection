# Phase 5 Test Strategy & Privacy Validation Protocol (v7)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v7)  
**Date:** December 2, 2026  
**Status:** Full-Tree Serialization (`num_iteration=-1`), P4 Split (P4a/P4b/P4c) + Full `dump_model()` Comparison, `SeedSequence`/`default_rng` CRN, Dynamic P2/P3/P6 Across All 6 Boosters, Phase 4 Ensemble Fidelity Gate (P10) — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v5 | Dynamic leaf count in P1 & P7; P9 (CRN reuse) added; topology + prediction unified in P4. |
| v6 | API corrected (`set_leaf_output` / `get_leaf_output`); P1 across 6 boosters; P2 dynamic; P4 save/reload; CI formula specified. |
| **v7** | **Added `num_iteration=-1` and tree-count checks; split P4 into P4a (clone fidelity), P4b (clipping + full recursive `dump_model()` check stripping only `leaf_value`), P4c (persistence fidelity); extended P2 to all 6 boosters; removed hardcoded $\sigma^*$ from P3 and P6; updated P9 to `SeedSequence([s, k])` + `default_rng` and removed cosine-similarity independence claim; added P10 for Phase 4 Tier 1 ensemble reproduction; noted $p_{\min}=0.0625$ for 5-pair Wilcoxon.** |

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy or Valid Record-Level Sensitivity:** Tests verify software correctness only. Because actual LightGBM tree splits, thresholds, and scaler parameters are data-dependent, no unit test establishes Differential Privacy.
> 2. **CANNOT Prove Statistical Independence via Finite Vector Checks:** Checking non-identity or cosine similarity between two sampled vectors checks distinctness of outputs, **not** mathematical independence. Independence of per-client streams follows from `SeedSequence([s, k])` architecture, not from an empirical single-pair cosine check.
> 3. **NO Predetermined Utility Thresholds:** No test asserts that any metric (F1, accuracy, recall, AUC) exceeds any target value or exhibits monotonic improvement across $\epsilon$.

---

## 2. Three-Tier Benchmark Consistency & Phase 4 Pre-Flight Gate

- **Tier 1 (Untouched Phase 4):** Loaded directly from `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt` with exact persisted weights from `models/federated/{iid,non_iid}/ensemble_meta.json`.
- **Tier 2 (Clipped Zero-Noise Reference, $\epsilon = \infty$, $\sigma^* = 0.0$):** Same boosters clamped to $[-2.0, +2.0]$ via `set_leaf_output()`, aggregated with the exact same `ensemble_meta.json` weights.
- **Tier 3 (Clipped + Perturbed Ensembles):** Same clamped boosters with CRN Gaussian noise ($\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$), aggregated with the exact same `ensemble_meta.json` weights.

**Mandatory consistency invariants across Tier 1, Tier 2, and Tier 3:**
1. Exact persisted weights from `ensemble_meta.json`, asserted to sum to `1.0` (`< 1e-6`).
2. Exact 31-feature list & ordering from `dataset/processed/feature_names.json` (`meta["features"]`).
3. Same preprocessed test matrix (`dataset/processed/test.csv`, preprocessed via `models/baseline/preprocessor.joblib`), exactly 3,264 rows.
4. Identical `0.5` classification threshold (`probs >= 0.5`).
5. **Pre-flight reproduction:** Untouched Tier 1 ensemble must reproduce the exact Phase 4 baseline metrics stored in `results/metrics/federated_evaluation.json` before any Tier 2/Tier 3 ensemble numbers are accepted.
6. **Unit isolation:** Individual-client diagnostics (`"client_{k}_individual"`) and ensemble evaluations (`"ensemble_{iid,non_iid}"`) are never mixed in cross-tier comparisons.

---

## 3. CRN Statistical Design & 5-Seed Power Limitations

### 3.1 Reproducible Client-Specific Generators
For experiment seed $s \in \{42, 43, 44, 45, 46\}$ and client $k \in \{0, 1, 2\}$:
- Instantiate `rng = np.random.default_rng(np.random.SeedSequence([s, k]))` (never global `numpy.random.seed()`).
- Sample `Z_s_k = rng.standard_normal(L_total_k)` once for `(s, k)`.
- Reuse `Z_s_k` across all $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ for `(s, k)`: `xi = sigma_star_k(eps) * Z_s_k`.

### 3.2 95% Confidence Interval & 5-Seed Wilcoxon Limitation
For $M = 5$ seeds (`df = 4`, $t_{0.025, 4} = 2.776$):
$$\text{CI}_{95} = \left[\bar{X} - 2.776 \cdot \frac{s_X}{\sqrt{5}},\; \bar{X} + 2.776 \cdot \frac{s_X}{\sqrt{5}}\right]$$

> [!WARNING]
> **Five-Seed Findings Are Preliminary:** With $M = 5$ paired seeds, the minimum possible two-sided Wilcoxon signed-rank $p$-value is $p_{\min} = 2 \times (1/2)^5 = \mathbf{0.0625} > 0.05$. Therefore, **Wilcoxon results with five pairs cannot establish statistical significance at the conventional two-sided $\alpha = 0.05$ level** and are reported strictly as descriptive preliminary diagnostics alongside paired $t$-tests.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

| ID | Function Name | Component | Exact Assertions & Acceptance Criteria |
|:---:|:---|:---|:---|
| **P1** | `test_leaf_extraction_dynamic_count_all_boosters` | `privacy/clipping.py` | Load all **six** `.txt` boosters (`models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`) via `lgb.Booster(model_file=path)`. For each: (a) call `dump_model()` and traverse `tree_info[t]["tree_structure"]` recursively; (b) record leaf counts per tree `leaves_per_tree`; (c) compute `L_total = sum(leaves_per_tree)` dynamically (no `T * L` formula or hardcoded `4650`); (d) validate every tree's leaf count individually (`count > 0` and matches `leaves_per_tree[t]`); (e) assert all raw leaves are finite; (f) clamp with $C_{\text{leaf}} = 2.0$ and assert $\max_l |\tilde{v}_l| \le 2.0$. |
| **P2** | `test_analytical_gaussian_solver_all_six_boosters` | `privacy/differential_privacy.py` | Extend to **all six** boosters (3 IID + 3 Non-IID). For each actual booster: (a) dynamically compute `L_total = sum(leaves_per_tree)` and `Delta_2 = 2 * C_leaf * sqrt(L_total)` separately for that booster; (b) solve for $\sigma^*$ at $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, $\delta = 10^{-5}$; (c) substitute $\sigma^*$ back into Balle & Wang (2018) CDF residual check and assert $|f(\sigma^*) - \delta| \le 10^{-6}$. No hardcoded sensitivity or `4650` assumption. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Dynamically extract `L_total` from Client 0 (IID), compute $\Delta_2$ and $\sigma^* = \sigma^*(\Delta_2, \epsilon=50.0, \delta=10^{-5})$ using the solver (no hardcoded `40.85`). Instantiate `rng = np.random.default_rng(np.random.SeedSequence([42, 0]))`, draw 100,000 samples scaled by $\sigma^*$, and assert empirical variance is within 3% of $(\sigma^*)^2$. *Software sampler check only.* |
| **P4a** | `test_p4a_clone_fidelity_and_tree_preservation` | `privacy/privacy_evaluator.py` | Load Client 0 (IID) `.txt` booster (`original`). Clone via `cloned = lgb.Booster(model_str=original.model_to_string(num_iteration=-1))`. Assert: (a) `cloned.num_trees() == original.num_trees()` (all trees preserved even if `best_iteration` is set); (b) predictions of `original` and untouched `cloned` match across all 3,264 test samples (`max(abs(p_orig - p_clone)) < 1e-5`). |
| **P4b** | `test_p4b_clipping_topology_and_leaf_correctness` | `privacy/clipping.py` + `privacy/privacy_evaluator.py` | Clone Client 0 (IID) via `model_to_string(num_iteration=-1)`, apply clamped leaf values $\tilde{v}_l$ via `set_leaf_output(tree_id, leaf_id, val)`. Assert: (a) `modified.num_trees() == original.num_trees()`; (b) recursively strip **only** `"leaf_value"` from every leaf node across `original.dump_model()` and `modified.dump_model()`, and assert **full deep equality of the entire remaining `dump_model()` structure** (not just five selected fields); (c) verify via `get_leaf_output()` and `dump_model()` that every leaf equals the clamped value $\tilde{v}_l$ within $10^{-9}$. **Explicitly do NOT assert that clipped predictions equal original predictions.** |
| **P4c** | `test_p4c_persistence_save_reload_fidelity` | `privacy/privacy_evaluator.py` | Save the clipped/modified in-memory booster to a temporary `.txt` file using `modified.save_model(tmp_path, num_iteration=-1)`. Reload via `reloaded = lgb.Booster(model_file=tmp_path)`. Assert: (a) `reloaded.num_trees() == modified.num_trees() == original.num_trees()` (all trees preserved); (b) `reloaded.get_leaf_output(...)` matches `modified` within $10^{-5}$; (c) predictions of in-memory `modified` and saved/reloaded `reloaded` match across all 3,264 test samples (`max(abs(p_in_mem - p_reloaded)) < 1e-5`). |
| **P5** | `test_clipping_leaf_boundary_via_set_leaf_output` | `privacy/clipping.py` | On a `num_iteration=-1` clone of Client 0 (IID), test `set_leaf_output()` boundary clamping (including synthetic out-of-range test values such as `-5.0`, `-2.0`, `0.5`, `+2.0`, `+5.0` clamped to `[-2.0, +2.0]` and written via `set_leaf_output()`). Assert via `get_leaf_output()` that interior values remain unmodified within $10^{-9}$, boundary/out-of-range values read back as `±2.0` within $10^{-9}$, tree count is unchanged, and full `dump_model()` structure with `leaf_value` stripped matches the original identically. |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` + `privacy/privacy_evaluator.py` | Dynamically extract `L_total`, $\Delta_2$, and $\sigma^*$ at $\epsilon = 1.0$, $\delta = 10^{-5}$ from Client 0 (IID) (no hardcoded `1017.57`). Generate noise with `SeedSequence([42, 0])` + `default_rng`, apply via `set_leaf_output()`, save with `num_iteration=-1`, reload, assert equal tree count, zero NaN/Inf, and $0.0 \le p_i \le 1.0$ across all 3,264 test samples. *No utility metric threshold assertion.* |
| **P7** | `test_conditional_accountant_dynamic_metadata` | `privacy/conditional_accountant.py` | Dynamically extract `leaves_per_tree` and `l_total = sum(leaves_per_tree)` from `models/federated/iid/client_0_booster.txt` (never hardcoded). Verify `sensitivity_delta2`, dynamic `sigma_star`, `num_iteration_export == -1`, `seed_sequence_entropy == [42, 0]`, `model_artifact == "models/federated/iid/client_0_booster.txt"`, presence of all reproducibility schema fields, and required disclaimer substrings in `crn_note` and `scope_disclaimer`. |
| **P8** | `test_stage1a_smoke_pipeline_execution` | `privacy/privacy_evaluator.py` | Run Stage 1a one-seed smoke test (Client 0 IID, seed `42`, $\epsilon = 50.0$, individual diagnostic `"client_0_individual"`). Verify metadata persistence, finite metric outputs, tree-count invariance, and zero threshold assertions on F1/accuracy. *(Stage 1b runs the 5-seed `[42..46]` feasibility report after P1–P10 pass.)* |
| **P9** | `test_crn_seedsequence_reproducibility_and_distinct_streams` | `privacy/differential_privacy.py` | For each client $k \in \{0, 1, 2\}$ (using dynamically computed `L_total_k` from each IID `.txt` booster — never hardcoded `4650`): (a) generate CRN base vector twice from `SeedSequence([42, k])` + `default_rng` and assert exact bit-for-bit reproducibility; (b) across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, assert normalized perturbations $\mathbf{\xi}_{\epsilon, 42, k} / \sigma_k^*(\epsilon)$ match $\mathbf{Z}_{42, k}$ within $10^{-10}$ (CRN vector reuse); (c) across distinct clients `(42, 0)`, `(42, 1)`, `(42, 2)`, assert generated vectors are distinct (`not np.allclose(...)`). *Explicitly does NOT claim that cosine similarity or distinctness checks prove statistical independence.* |
| **P10** | `test_phase4_tier1_ensemble_baseline_reproduction` | `privacy/privacy_evaluator.py` | Load untouched IID and Non-IID `.txt` boosters and exact weights from `models/federated/{iid,non_iid}/ensemble_meta.json`. Verify: (a) weights sum to `1.0` (`< 1e-6`); (b) exact 31 features from `dataset/processed/feature_names.json` (`test.csv`, 3,264 rows); (c) `0.5` classification threshold; (d) Tier 1 soft-voting ensemble reproduces `results/metrics/federated_evaluation.json` metrics (`82.08%` IID Attack F1, `75.47%` Non-IID Attack F1, etc.) within `1e-6`. |

---

## 5. Explicitly Withdrawn Tests

> ~~**P6 (v3): `test_parallel_composition_accounting`** — Global $\epsilon_{\text{global}} = \max_k(\epsilon_k)$ accounting.~~  
> **Reason:** Invalidated by central `StandardScaler` coupling across client partitions. Permanently withdrawn.

---

## 6. Artifact Integrity Rules

- **Read-Only / Untouched:** `models/baseline/*`, `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`, `models/federated/{iid,non_iid}/ensemble_meta.json`, `dataset/processed/*`, `results/metrics/federated_evaluation.json`.
- **Phase 5 Outputs Only:** `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt`, `results/metrics/privacy_utility_tradeoff.json`, `results/figures/privacy_utility_tradeoff.png`.
- **Stop Rule:** No implementation code or test execution occurs until v7/v8 planning documents are explicitly approved.
