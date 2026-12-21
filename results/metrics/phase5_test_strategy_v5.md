# Phase 5 Test Strategy & Privacy Validation Protocol (v5)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v5)  
**Date:** November 30, 2026  
**Status:** Dynamic Leaf Count in P1 & P7, CRN Reuse Verified (P9), Zero-Noise Topology + Prediction Test Unified (P4) — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
| :---: | :--- |
| v2 | Initial test suite; removed forced F1 monotonicity. |
| v3 | Three-tier protocol; withdrawn parallel composition test. |
| v4 | CRN paired design; P4 strengthened; P5 & P7 added. |
| **v5** | **P1 & P7 updated for dynamic leaf count; P4 unified for topology + prediction; P9 (CRN vector reuse) added; CRN clarified as experimental pairing only; all tests free of predetermined F1 expectations.** |

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy:** Passing a unit test that verifies generated noise has empirical variance $\approx (\sigma^*)^2$ confirms that the software's Gaussian pseudorandom number generator is functioning correctly. **It DOES NOT prove Differential Privacy.** Differential Privacy is a worst-case mathematical guarantee across all possible dataset pairs and output sets.
> 2. **CANNOT Validate Privacy Accounting:** Verifying that the conditional accountant records $\Delta_2 = f(L_{\text{total}}, C_{\text{leaf}})$ correctly confirms arithmetic correctness, not DP. The sensitivity bound is conditional on fixed public topology, which the actual model does not satisfy.
> 3. **Purpose of Software Tests:** Software tests validate:
>    - Correct implementation of leaf extraction (all leaves found, correct count).
>    - Correct implementation of leaf clamping (boundary conditions, topology preserved).
>    - Root-finding numerical convergence for the Analytical Gaussian solver.
>    - Zero-noise structural identity: tree count, topology, features, thresholds, and predictions must be byte-for-byte identical.
>    - CRN vector reuse: the identical base Gaussian vector $\mathbf{Z}_s$ is used for all $\epsilon$ values under seed $s$.
>    - Model inference stability (valid probabilities $[0.0, 1.0]$, zero NaN/Inf values).
>    - Metadata completeness and format validity.
> 4. **NO Predetermined Scientific Outcomes:** Unit tests must **NOT** assert that any metric (F1, accuracy, recall) exceeds any particular threshold, or that utility at one $\epsilon$ is superior to another. If noise destroys utility at all tested $\epsilon$ values, the test suite must record and faithfully report that outcome.

---

## 2. Three-Tier Benchmark Protocol

```text
+-------------------------------+------------------------------+----------------------------+
| TIER 1: Untouched Phase 4     | TIER 2: Clipped Zero-Noise   | TIER 3: Noisy Ensembles    |
| (Unclipped, No Noise)         | (C=2.0, sigma*=0 / eps=inf)  | (C=2.0, eps in {1,5,10,50})|
+-------------------------------+------------------------------+----------------------------+
| Original Phase 4 models.      | Clamped leaves; zero noise   | Same clamped leaves with   |
| Reference for total distortion | injected. Reference for      | Gaussian noise injected.   |
| from clipping + noise.        | isolating pure noise effect. | Evaluated vs Tier 2.       |
| IID F1: 82.08%                |                              |                            |
| Non-IID F1: 75.47%            |                              |                            |
+-------------------------------+------------------------------+----------------------------+
```

### Comparison Rules:
1. **Tier 1 → Tier 2:** Measures the pure effect of leaf clamping (no noise).
2. **Tier 2 → Tier 3:** Measures the pure effect of Gaussian noise addition at each $\epsilon$ level.

---

## 3. CRN Statistical Design — Experimental Pairing Only

> [!IMPORTANT]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.**
> Sharing base vector $\mathbf{Z}_s$ across different $\epsilon$ levels for the same seed $s$ eliminates directional noise variance from observed utility differences, making it easier to detect the effect of noise magnitude. It provides no privacy protection and does not alter $(\epsilon, \delta)$ parameters.

For each seed $s \in \{42, 43, 44, 45, 46\}$:
- Sample once: $\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$
- For all $\epsilon$ levels: $\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$

This yields matched pairs $(\epsilon_A, s)$ and $(\epsilon_B, s)$ for paired hypothesis testing.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

### Test Catalogue

| ID | Function Name | Component | Assertion / Acceptance Criteria |
|:---:|:---|:---|:---|
| **P1** | `test_leaf_extraction_and_dynamic_count` | `privacy/clipping.py` | Load each of the three IID client boosters. For each: (a) extract leaf values using the JSON traversal procedure; (b) compute $L_{\text{total}}$ **dynamically** from the booster structure; (c) assert that the dynamically computed $L_{\text{total}}$ equals $T \times L$ (from tree and leaves-per-tree counts); (d) assert all $L_{\text{total}}$ leaves satisfy $\|v_l\|_\infty < \infty$ (finite values) before clamping; (e) after clamping, assert $\max_l |v_l| \le 2.0$ with zero violations. No hardcoded assumption of 4,650. |
| **P2** | `test_analytical_gaussian_solver_accuracy` | `privacy/differential_privacy.py` | Compute $\sigma^*$ via `scipy.optimize.brentq` for each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ with $\Delta_2 = 272.76$, $\delta = 10^{-5}$. For each: substitute $\sigma^*$ back into the Balle & Wang (2018) CDF equation; assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Draw 100,000 samples from $\mathcal{N}(0, (\sigma^*)^2)$ for $\sigma^* = 40.85$. Assert empirical variance is within 3% of $(\sigma^*)^2$. *Documented explicitly as a software sampler correctness test. Does NOT validate Differential Privacy.* |
| **P4** | `test_zero_noise_topology_and_prediction_invariance` | `privacy/differential_privacy.py` + `clipping.py` | Clamp leaves of Client 0 (IID). Set $\sigma^* = 0$ (zero-noise, $\epsilon = \infty$). Reconstruct booster. Assert **all** of the following hold simultaneously: (a) reconstructed booster has the same number of trees $T$ as the original; (b) for every internal node in every tree, `"split_feature"`, `"threshold"`, and child node indices are byte-for-byte identical to the original; (c) for every leaf node, `"leaf_value"` is within $10^{-9}$ of the clamped value (not the original, since clamping may have changed values); (d) for all 3,264 test samples, $|p_{\text{reconstructed}}(x) - p_{\text{clipped\_reference}}(x)| < 10^{-5}$, where $p_{\text{clipped\_reference}}$ is computed directly from the clamped-leaf booster without JSON round-trip, to confirm round-trip fidelity. |
| **P5** | `test_clipping_leaf_boundary_invariance` | `privacy/clipping.py` | Create a synthetic flat leaf vector spanning $[-5.0, +5.0]$ with values at exact boundaries and beyond. Assert: (a) values in $(-2.0, +2.0)$ are unmodified to full float64 precision; (b) values $\ge 2.0$ are clamped to exactly $+2.0$; (c) values $\le -2.0$ are clamped to exactly $-2.0$; (d) a synthetic booster model dict with these values has all non-leaf-value fields unchanged after the clamping procedure. |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` | Perturb Client 0 booster under highest noise ($\epsilon = 1.0$, $\sigma^* = 1{,}017.57$), seed 42. Assert: (a) reconstructed booster loads into LightGBM C++ engine without error; (b) `booster.predict()` produces zero NaN or Inf values; (c) all output probabilities satisfy $0.0 \le p_i \le 1.0$ for all 3,264 test samples. *Make no assertion on F1-score, accuracy, or any other utility metric.* |
| **P7** | `test_conditional_accountant_dynamic_sensitivity` | `privacy/conditional_accountant.py` | Instantiate the conditional accountant for Client 0 (IID), $C_{\text{leaf}} = 2.0$, $\epsilon = 50.0$. Assert: (a) $L_{\text{total}}$ is **dynamically read** from the booster artifact, not taken from a constant; (b) $\Delta_2$ is computed as $2 \times C_{\text{leaf}} \times \sqrt{L_{\text{total}}}$ and matches the expected value within $10^{-2}$; (c) stored $\sigma^*$ matches the solver output for the recorded $(\Delta_2, \epsilon, \delta)$; (d) the metadata record contains all required fields from the reproducibility schema (client_id, partition_type, model_artifact, tree_count, leaves_per_tree, l_total, clipping_threshold, sensitivity_delta2, nominal_epsilon, sigma_star, delta, seed, test_set_identifier, evaluation_type, tier, crn_note, scope_disclaimer); (e) `scope_disclaimer` contains the substring `"nominal noise-calibration parameter"` and `"does not establish model-level Differential Privacy"`. |
| **P8** | `test_evaluation_pipeline_execution_and_reporting` | `privacy/privacy_evaluator.py` | Execute Stage 1 evaluation: Client 0 (IID), $\epsilon = 50.0$, 5 seeds. Assert: (a) all metrics (Accuracy, Recall, Precision, Attack F1, Macro F1, AUC) are finite floats in valid ranges; (b) mean, standard deviation, and 95% CI are recorded for each metric; (c) the output JSON contains all required metadata fields per run record; (d) **no assertion on whether any metric value exceeds any threshold**. |
| **P9** | `test_crn_base_vector_reuse_across_epsilon` | `privacy/differential_privacy.py` | For seed 42 and $L_{\text{total}} = 4{,}650$: generate CRN perturbations for $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$. Assert: (a) the normalized perturbation vector $\mathbf{\xi}_{\epsilon, s} / \sigma^*(\epsilon)$ is **identical** (within float64 precision, $< 10^{-10}$ element-wise difference) across all four $\epsilon$ values — confirming that the same base $\mathbf{Z}_s$ is reused; (b) the magnitude $\|\mathbf{\xi}_{\epsilon, s}\|_2$ scales proportionally to $\sigma^*(\epsilon)$, i.e. $\|\mathbf{\xi}_{1.0, s}\|_2 / \|\mathbf{\xi}_{50.0, s}\|_2 \approx \sigma^*(1.0) / \sigma^*(50.0) = 1017.57 / 40.85$ within $10^{-3}$; (c) for a different seed $s' \neq s$, the normalized vector is different from $\mathbf{Z}_s$. *This test validates CRN implementation correctness as an experimental pairing technique, not as a privacy mechanism.* |

---

## 5. Test Changes Summary (v4 → v5)

| Test | Change |
| :--- | :--- |
| **P1** | Renamed to `test_leaf_extraction_and_dynamic_count`. Removes hardcoded leaf count reference (4,650). Now validates dynamic $L_{\text{total}}$ computation and cross-checks $T \times L$ equality. |
| **P4** | Renamed to `test_zero_noise_topology_and_prediction_invariance`. Explicitly tests both topology preservation (all split node fields byte-for-byte identical) **and** prediction equivalence (round-trip fidelity vs. in-memory clamped reference). Both checks are required simultaneously. |
| **P7** | Renamed to `test_conditional_accountant_dynamic_sensitivity`. Now asserts dynamic $L_{\text{total}}$ reading and all required reproducibility metadata fields are present. Verifies scope disclaimer text. |
| **P9** | **New.** `test_crn_base_vector_reuse_across_epsilon`. Verifies that the identical $\mathbf{Z}_s$ vector is used for all $\epsilon$ under a given seed, confirming correct CRN implementation. Labels CRN explicitly as experimental pairing. |
| All | No test asserts a predetermined F1-score, accuracy, or other utility threshold. |

---

## 6. Explicitly Withdrawn Tests

> ~~**P6 (v3): `test_parallel_composition_accounting`** — Verify that accountant applies $\epsilon_{\text{global}} = \max_k(\epsilon_k)$ across disjoint client partitions.~~

**Reason:** As documented in `phase5_mathematical_review_v5.md` (Section 4), the centralized `StandardScaler` couples client datasets. Parallel composition does not hold. This test is permanently withdrawn.

---

## 7. Artifact Directory Structure & Integrity Rules

**Untouched (No Modifications Permitted):**
- `models/baseline/lightgbm_baseline.joblib`
- `models/federated/iid/client_{0,1,2}.joblib`
- `models/federated/non_iid/client_{0,1,2}.joblib`
- `results/metrics/federated_evaluation.json`

**Phase 5 New Artifacts:**
- `models/privacy/{iid,non_iid}/` — Privatized reconstructed boosters
- `results/metrics/privacy_utility_tradeoff.json` — Full reproducibility records
- `results/figures/privacy_utility_tradeoff.png` — Privacy-utility tradeoff visualization

**Execution Rule:** No implementation code or tests will be executed until Mathematical Review (v5), Implementation Plan (v6), and this Test Strategy (v5) have been explicitly approved.
