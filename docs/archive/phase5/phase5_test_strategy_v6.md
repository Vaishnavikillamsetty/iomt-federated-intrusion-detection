# Phase 5 Test Strategy & Privacy Validation Protocol (v6)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v6)  
**Date:** November 30, 2026  
**Status:** API Corrected (`set_leaf_output`), Dynamic Leaf Count, CRN Client-Indexed Seeds, Ensemble/Individual Distinction, CI Formula Specified — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v4 | CRN; P4 strengthened; P5 & P7 added; parallel composition test withdrawn. |
| v5 | Dynamic leaf count in P1 & P7; P9 (CRN reuse) added; topology + prediction unified in P4. |
| **v6** | **API corrected throughout (set_leaf_output / get_leaf_output); P1 uses sum(leaves_per_tree) across all six boosters; P2 dynamic sensitivity; P4 non-leaf field comparison + save/reload round-trip; P5 adapted to set_leaf_output; P7 dynamic leaf count; P9 client-indexed seed and hardcode removed; independent client streams specified; Stage 1a smoke vs. Stage 1b feasibility clarified; 95% CI formula specified.** |

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy.** Tests verify software correctness only. DP is a worst-case mathematical guarantee; it cannot be validated by sampling or running predictions.
> 2. **CANNOT Validate Privacy Accounting.** The sensitivity bound is conditional on fixed public topology, which the actual model does not satisfy. Correct arithmetic does not imply a valid DP bound.
> 3. **Purpose of tests:**
>    - Correct leaf extraction via `dump_model()` traversal (all leaves found, correct count per tree).
>    - Correct leaf clamping (boundary conditions, topology fields unmodified).
>    - Solver numerical convergence.
>    - Zero-noise structural invariance: topology, leaf values, and predictions must be preserved.
>    - `set_leaf_output` / `get_leaf_output` round-trip fidelity.
>    - Save-and-reload prediction consistency between in-memory and disk-loaded boosters.
>    - CRN vector reuse across $\epsilon$ within each client; independent streams across clients.
>    - Metadata completeness.
> 4. **NO Predetermined Scientific Outcomes.** No test asserts that any metric (F1, accuracy, recall) exceeds any value or that one $\epsilon$ yields better utility than another.

---

## 2. Three-Tier Benchmark Protocol

```text
+-------------------------------+------------------------------+----------------------------+
| TIER 1: Untouched Phase 4     | TIER 2: Clipped Zero-Noise   | TIER 3: Noisy Ensembles    |
| (Unclipped, No Noise)         | (C=2.0, sigma*=0 / eps=inf)  | (C=2.0, eps in {1,5,10,50})|
+-------------------------------+------------------------------+----------------------------+
| Original Phase 4 models.      | Clamped leaves; zero noise   | Clamped leaves with        |
| IID ensemble F1: 82.08%       | (sigma*=0). Reference for    | Gaussian noise injected.   |
| Non-IID ensemble F1: 75.47%   | isolating pure noise effect. | Evaluated vs Tier 2 only.  |
| Read-only. Never recomputed.  | Compared vs Tier 1.          |                            |
+-------------------------------+------------------------------+----------------------------+
```

**Consistency requirement:** All three tiers use the same 3,264 test samples, same ensemble weights $w_k$, and same threshold (0.5) when comparing ensemble results. Individual-client diagnostics and ensemble results are reported separately and never mixed in a single comparison row.

---

## 3. CRN Statistical Design — Experimental Pairing Only

> [!IMPORTANT]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.** It does not alter $(\epsilon, \delta)$ parameters and provides no privacy protection.

**Within each client (CRN sharing across $\epsilon$):**
- For client $k$, seed $s$: use `client_seed = s + k * 100`.
- Sample `Z_s_k = numpy.random.standard_normal(L_total)` once using `numpy.random.seed(client_seed)`.
- For all $\epsilon$ values: `xi_eps_s_k = sigma_star(eps) * Z_s_k`.
- The **same** `Z_s_k` is used for all $\epsilon$ under `(client_id=k, seed=s)`.

**Across clients (independent noise streams):**
- Because `client_seed` differs per client ($k \in \{0, 1, 2\}$), noise vectors are statistically independent across clients.

**Paired statistical testing:**
$$\Delta_{\text{F1}, s}(\epsilon_A, \epsilon_B) = \text{F1}(\epsilon_A, s) - \text{F1}(\epsilon_B, s)$$
Evaluated with paired $t$-test and Wilcoxon signed-rank test across $M = 5$ seeds.

---

## 4. 95% Confidence Interval Calculation

For any metric $X$ evaluated at $M = 5$ seeds:
1. **Sample mean:** $\bar{X} = \frac{1}{M}\sum_{m=1}^M X_m$
2. **Sample standard deviation:** $s_X = \sqrt{\frac{1}{M-1}\sum_{m=1}^M (X_m - \bar{X})^2}$
3. **Standard error:** $\text{SE} = s_X / \sqrt{M}$
4. **95% CI using Student's $t$ with $M-1 = 4$ degrees of freedom** ($t_{0.025, 4} = 2.776$):
   $$\text{CI}_{95} = \left[\bar{X} - 2.776 \cdot \text{SE},\; \bar{X} + 2.776 \cdot \text{SE}\right]$$

All reported CIs use this formula. With $M = 5$, all results are labelled **"Preliminary Feasibility Findings"**.

---

## 5. Stage 1 Clarification: Smoke Test vs. Feasibility Test

| | Stage 1a: Smoke Test | Stage 1b: Five-Seed Feasibility |
|:---|:---|:---|
| **Seeds** | Seed 42 only | Seeds 42, 43, 44, 45, 46 |
| **Epsilon** | 50.0 only | 50.0 only |
| **Client** | Client 0 (IID) only | Client 0 (IID) only |
| **Evaluation unit** | Individual-client diagnostic | Individual-client diagnostic |
| **Purpose** | Confirm API works end-to-end; validate all structural assertions; check inference produces valid probabilities | Compute mean, std, 95% CI across 5 seeds; assess variance; decide Stage 2 feasibility |
| **Gate** | Must pass before Stage 1b runs | Report to user before Stage 2 approval |

Stage 2 (full multi-seed sweep, all clients, all $\epsilon$, ensemble evaluation) proceeds only after Stage 1b results are reviewed and approved.

---

## 6. Planned Unit Test Suite (`tests/test_privacy.py`)

### Test Catalogue

| ID | Function Name | Component | Assertion / Acceptance Criteria |
|:---:|:---|:---|:---|
| **P1** | `test_leaf_extraction_dynamic_count_all_boosters` | `privacy/clipping.py` | Load all **six** Phase 4 boosters via `lgb.Booster(model_file=path)` from their `.txt` artifacts (`models/federated/{iid,non_iid}/client_{k}_booster.txt`). For each: (a) call `booster.dump_model()` and traverse `tree_info[t]["tree_structure"]` recursively; (b) count leaf nodes per tree; (c) compute `L_total = sum(leaves_per_tree)` — **no reference to 4,650 or $T \times L$ formula**; (d) assert `L_total > 0` and equals the sum of per-tree counts; (e) assert all leaf values are finite; (f) after clamping, assert $\max_l |\tilde{v}_l| \le 2.0$ with zero violations; (g) validate every tree's leaf count individually (not just the total). |
| **P2** | `test_analytical_gaussian_solver_dynamic_sensitivity` | `privacy/differential_privacy.py` | For each of the three IID client boosters: (a) dynamically extract `L_total` from that booster; (b) compute `Delta_2 = 2 * C_leaf * sqrt(L_total)` from the actual dynamic value; (c) solve for $\sigma^*$ for each $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ using that `Delta_2`; (d) assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$. **Do not use a fixed 272.76 as a general constant; recompute from the booster.** The 272.76 figure may appear as an expected value assertion only if the test has already verified that `L_total = 4650`. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Draw 100,000 samples from $\mathcal{N}(0, (40.85)^2)$ (using $\sigma^* = 40.85$ for $\epsilon = 50.0$). Assert empirical variance is within 3% of $(40.85)^2$. *Software sampler correctness test only. Does NOT validate Differential Privacy.* |
| **P4** | `test_zero_noise_topology_and_prediction_invariance` | `privacy/clipping.py` + `privacy/differential_privacy.py` | For Client 0 (IID) loaded via `lgb.Booster(model_file="models/federated/iid/client_0_booster.txt")`: (a) extract and clamp leaf values; (b) clone booster via `lgb.Booster(model_str=original_booster.model_to_string())`; (c) apply clamped values via `set_leaf_output()`, verify via `get_leaf_output()` (all within $10^{-9}$); (d) **compare every non-leaf structural field** in `dump_model()` output between the modified booster and the original — assert `"split_feature"`, `"threshold"`, `"split_index"`, `"left_child"`, `"right_child"` are identical for every internal node in every tree; (e) assert leaf values in modified booster equal the clamped values (within $10^{-9}$), not the original raw values; (f) save modified booster via `save_model()`, reload via `lgb.Booster(model_file=...)`; (g) compare predictions from the **in-memory modified booster** vs. the **saved-and-reloaded booster** for all 3,264 test samples — assert $|p_{\text{in-memory}} - p_{\text{reloaded}}| < 10^{-5}$ for all samples. |
| **P5** | `test_clipping_leaf_boundary_via_set_leaf_output` | `privacy/clipping.py` | Using Client 0 (IID): (a) identify all leaves whose raw values fall outside $(-2.0, +2.0)$; (b) apply clamping and write via `set_leaf_output()`; (c) verify via `get_leaf_output()` that clamped leaves read back as exactly $+2.0$ or $-2.0$ within $10^{-9}$; (d) verify via `get_leaf_output()` that leaves whose raw values were already in $(-2.0, +2.0)$ are **unchanged** within $10^{-9}$; (e) assert that `dump_model()` on the modified booster shows all split-node fields byte-for-byte identical to the original. |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` + `privacy_evaluator.py` | For Client 0 (IID), $\epsilon = 1.0$ ($\sigma^* = 1{,}017.57$), `client_seed = 42 + 0 * 100 = 42`: (a) apply perturbed leaf values via `set_leaf_output()`; (b) save via `save_model()` and reload via `lgb.Booster(model_file=...)`; (c) assert reloaded booster produces zero NaN/Inf values; (d) assert all output probabilities satisfy $0.0 \le p_i \le 1.0$ for all 3,264 test samples. *Make no assertion on F1-score, accuracy, or any utility metric.* |
| **P7** | `test_conditional_accountant_dynamic_metadata` | `privacy/conditional_accountant.py` | For Client 0 (IID), $C_{\text{leaf}} = 2.0$, $\epsilon = 50.0$, seed $s = 42$: (a) the accountant must call `clipping.py` to obtain `leaves_per_tree` from the actual booster and compute `l_total = sum(leaves_per_tree)` — assert no hardcoded constants used; (b) assert `sensitivity_delta2 == 2 * 2.0 * sqrt(l_total)` within $10^{-2}$; (c) assert `sigma_star` matches the solver output for `(sensitivity_delta2, epsilon=50.0, delta=1e-5)` within $10^{-4}$; (d) assert the metadata record contains **all** fields from the reproducibility schema: `client_id`, `partition_type`, `model_artifact`, `tree_count`, `leaves_per_tree` (a list), `l_total`, `clipping_threshold`, `sensitivity_delta2`, `nominal_epsilon`, `sigma_star`, `delta`, `seed`, `client_seed`, `test_set_identifier`, `evaluation_type`, `evaluation_unit`, `tier`, `accuracy` (or placeholder), `attack_f1` (or placeholder), `crn_note`, `scope_disclaimer`; (e) assert `crn_note` contains the substring `"not a privacy mechanism"`; (f) assert `scope_disclaimer` contains the substring `"does not establish model-level or record-level Differential Privacy"`. |
| **P8** | `test_evaluation_pipeline_execution_and_reporting` | `privacy/privacy_evaluator.py` | Execute Stage 1a (Client 0 IID, $\epsilon = 50.0$, seed 42 only). Assert: (a) a metadata record is written with all required fields; (b) all metrics are finite floats; (c) evaluation unit is labelled `"client_0_individual"`; (d) **no assertion on whether any metric exceeds any threshold**. |
| **P9** | `test_crn_client_indexed_seeds_and_vector_reuse` | `privacy/differential_privacy.py` | (a) For Client 0 (IID), seed 42: `client_seed_0 = 42 + 0*100 = 42`. Draw `Z_0 = numpy.random.standard_normal(L_total_0)` using that seed. For $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, assert that the normalized perturbation `xi_eps / sigma_star(eps)` is identical to `Z_0` within $10^{-10}$ element-wise — confirming CRN reuse. (b) For Client 1 (IID), seed 42: `client_seed_1 = 42 + 1*100 = 142`. Draw `Z_1`. Assert that `Z_1` differs from `Z_0` (cosine similarity $\neq 1.0$), confirming independent client noise streams. (c) Assert that perturbation magnitude scales correctly: $\|\mathbf{\xi}_{\epsilon_A, 42, 0}\|_2 / \|\mathbf{\xi}_{\epsilon_B, 42, 0}\|_2 \approx \sigma^*(\epsilon_A) / \sigma^*(\epsilon_B)$ within $10^{-3}$. (d) **Do not hardcode the vector length**; derive `L_total_0` and `L_total_1` dynamically from their respective boosters. *This test validates CRN implementation correctness as an experimental pairing technique, not as a privacy mechanism.* |

---

## 7. Test Changes Summary (v5 → v6)

| Test | Change |
|:---|:---|
| **P1** | Renamed. Tests all **six** boosters (IID + Non-IID). Uses `sum(leaves_per_tree)` from `dump_model()` traversal — not $T \times L$. Validates per-tree leaf count individually. |
| **P2** | Sensitivity computed dynamically from each tested booster. The fixed value 272.76 may appear as an *assertion* only after `L_total = 4650` is independently confirmed — not as an input assumption. |
| **P4** | Now specifies: (1) compare **every** non-leaf structural field; (2) assert leaf values equal the **clamped** values (not originals); (3) compare predictions from **in-memory modified booster** vs. **saved-and-reloaded booster** (not vs. a separate clamped reference). Uses `set_leaf_output` / `save_model` / `lgb.Booster(model_file=...)` API. |
| **P5** | Adapted to `set_leaf_output()` / `get_leaf_output()` API instead of JSON manipulation. |
| **P7** | Asserts `leaves_per_tree` is a list (from actual booster), `l_total = sum(...)`, `client_seed` field present. All 22+ metadata fields explicitly listed. |
| **P9** | Hardcoded 4,650 removed. `L_total` derived dynamically per client. Client-indexed seeds tested explicitly (`client_seed_0 = 42`, `client_seed_1 = 142`). Independent cross-client streams verified. |
| All | No test asserts a predetermined F1 or utility threshold. |

---

## 8. Explicitly Withdrawn Tests

> ~~**P6 (v3): `test_parallel_composition_accounting`** — Verify $\epsilon_{\text{global}} = \max_k(\epsilon_k)$.~~

**Reason:** The centralized `StandardScaler` couples client datasets. Parallel composition does not hold. This test is permanently withdrawn.

---

## 9. Artifact Directory Structure & Integrity Rules

**Untouched (No Modifications Permitted):**
- `models/baseline/lightgbm_baseline.joblib`
- `models/federated/iid/client_0_booster.txt`, `client_1_booster.txt`, `client_2_booster.txt`
- `models/federated/non_iid/client_0_booster.txt`, `client_1_booster.txt`, `client_2_booster.txt`
- `models/federated/iid/ensemble_meta.json`, `models/federated/non_iid/ensemble_meta.json`
- `results/metrics/federated_evaluation.json`

**Phase 5 New Artifacts:**
- `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt`
- `results/metrics/privacy_utility_tradeoff.json`
- `results/figures/privacy_utility_tradeoff.png`

**Execution Rule:** No implementation code or tests will be executed until Mathematical Review (v6), Implementation Plan (v7), and this Test Strategy (v6) have been explicitly approved.
