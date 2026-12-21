# Phase 5 Test Strategy & Privacy Validation Protocol (v4)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v4)  
**Date:** November 30, 2026  
**Status:** CRN Paired Design, Withdrawn Parallel Composition Accounting, Strengthened Unit Tests — Awaiting Final Approval  

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy:** Passing a unit test that verifies generated noise has empirical variance $\approx (\sigma^*)^2$ confirms that the software's Gaussian pseudorandom number generator is functioning correctly. **It DOES NOT prove Differential Privacy.** Differential Privacy is a worst-case mathematical guarantee across all possible dataset pairs and output sets.
> 2. **Purpose of Software Tests:** Software tests validate:
>    - Implementation correctness of leaf clamping within $[-C_{\text{leaf}}, +C_{\text{leaf}}]$.
>    - Root-finding numerical convergence for the Analytical Gaussian solver.
>    - Zero-noise structural identity invariance (tree count, topology, predictions).
>    - Model inference stability (valid probabilities $[0.0, 1.0]$, zero NaN/Inf values).
>    - That experimental results and descriptive metrics are generated, recorded, and summarized without software corruption.
> 3. **NO Predetermined Scientific Outcomes:** Unit tests must **NOT** force a specific scientific conclusion (such as asserting that utility at $\epsilon = 50.0$ must exceed $\epsilon = 1.0$). If the conservative sensitivity bound produces noise that disrupts utility across all evaluated regimes, the test suite must record and report that empirical fact faithfully.

---

## 2. Three-Tier Benchmark Protocol

To isolate confounding variables (leaf clipping distortion vs. Gaussian noise disruption), the evaluation establishes **three distinct benchmark tiers**:

```text
+---------------------------------------------------------------------------------------------------+
|                                  THREE-TIER EVALUATION PROTOCOL                                   |
+------------------------------------+------------------------------------+-------------------------+
| TIER 1: Untouched Phase 4 Baseline | TIER 2: Clipped Zero-Noise Model   | TIER 3: Noisy Ensembles |
| (Unclipped, Noise = 0)             | (Clipped C=2.0, Noise = 0)         | (Clipped C=2.0, eps)    |
+------------------------------------+------------------------------------+-------------------------+
| Measures original unregularized    | Isolates the deterministic impact  | Measures the pure       |
| federated performance.             | of clamping extreme log-odds       | stochastic effect of    |
| Authoritative WUSTL Test:          | without any stochastic noise.      | Gaussian noise across   |
| - IID F1: 82.08%                   | Directly compared against Tier 1   | nominal eps in          |
| - Non-IID F1: 75.47%               | to quantify clipping distortion.   | {1, 5, 10, 50} (5 seeds)|
+------------------------------------+------------------------------------+-------------------------+
```

### Protocol Comparison Rules:
1. **Tier 1 vs. Tier 2 Comparison:**
   Evaluate Tier 2 against Tier 1 to measure the exact "Clipping Distortion Penalty" on F1-score, accuracy, and calibration before any noise is injected.
2. **Tier 2 vs. Tier 3 Comparison:**
   Evaluate Tier 3 models directly against Tier 2 (the identical clipped booster before noise) to measure the pure effect of Gaussian noise addition.

---

## 3. Multi-Seed Statistical Methodology: Common Random Numbers (CRN)

### 3.1 Motivation & Design Rationale
If independent random seeds are used for each $\epsilon$ level, the direction of the perturbation vector $\mathbf{\xi} \in \mathbb{R}^{4650}$ varies independently across runs.
An observed difference $\text{F1}(\epsilon_A) - \text{F1}(\epsilon_B)$ may then partially reflect random directional variation rather than the effect of noise magnitude $\sigma^*(\epsilon)$.

The **Common Random Numbers (CRN)** design controls this by using the same directional base vector for all $\epsilon$ evaluations within a seed, isolating the pure effect of scaling $\sigma^*$.

### 3.2 CRN Perturbation Construction
For each experimental seed $s \in \{42, 43, 44, 45, 46\}$:
1. Sample one fixed base Gaussian vector at seed $s$:
   $$\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$$
2. For each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, construct the scaled perturbation:
   $$\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$$
3. Perturbed leaf vector: $\mathbf{v}_{\epsilon, s} = \tilde{\mathbf{v}} + \mathbf{\xi}_{\epsilon, s}$

This yields a fully paired structure: for every pair $(\epsilon_A, \epsilon_B)$ under seed $s$, the perturbation directions are identical and only their magnitudes differ.

### 3.3 Sample Size & Feasibility Designation
- Initial evaluation uses **$M = 5$ independent seeds** (`[42, 43, 44, 45, 46]`).
- All 5-seed metrics will be clearly designated as **"Preliminary Feasibility Findings"**.
- If tighter confidence intervals are required, the seed count can be extended to $M = 20$ or $M = 30$ in future iterations.

### 3.4 Statistical Metrics Reported
For every metric $X \in \{\text{Accuracy}, \text{Recall}, \text{Precision}, \text{F1}, \text{AUC}, \text{FPR}, \text{FNR}\}$, compute:
1. **Sample Mean:** $\bar{X} = \frac{1}{M} \sum_{m=1}^M X_m$
2. **Sample Standard Deviation:** $s_X = \sqrt{\frac{1}{M-1} \sum_{m=1}^M (X_m - \bar{X})^2}$
3. **95% Student's $t$ Confidence Interval:**
   $$\text{CI}_{95} = \left[ \bar{X} - t_{0.025, M-1} \frac{s_X}{\sqrt{M}}, \; \bar{X} + t_{0.025, M-1} \frac{s_X}{\sqrt{M}} \right]$$

### 3.5 Paired Statistical Comparison Under CRN
Under CRN, every two $\epsilon$ levels sharing seed $s$ form a **matched pair**.
For budget levels $\epsilon_A$ and $\epsilon_B$, the per-seed paired difference is:
$$\Delta_{\text{F1}, s}(\epsilon_A, \epsilon_B) = \text{F1}(\epsilon_A, s) - \text{F1}(\epsilon_B, s)$$

Hypothesis tests applied to these $M = 5$ paired differences:
- **Paired Student's $t$-test:** $H_0: \mathbb{E}[\Delta_{\text{F1}}] = 0$, two-sided, $\alpha = 0.05$
- **Wilcoxon Signed-Rank Test:** Non-parametric alternative robust to deviations from normality

> [!NOTE]
> With $M = 5$ seeds, statistical power is limited. All test results will be clearly reported as **preliminary** and interpreted conservatively.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

### Test Catalogue

| Test ID | Test Function Name | Focus Component | Exact Assertion / Acceptance Criteria |
| :---: | :--- | :--- | :--- |
| **P1** | `test_leaf_clipping_bounds` | `privacy/clipping.py` | Parse all $L_{\text{total}} = 4,650$ leaves in clipped booster. Assert $\max_l |v_l| \le C_{\text{leaf}}$ for $C_{\text{leaf}} = 2.0$. Zero leaves violate bound. |
| **P2** | `test_analytical_gaussian_solver_accuracy` | `privacy/differential_privacy.py` | Compute $\sigma^*$ via `scipy.optimize.brentq`. Substitute $\sigma^*$ into Balle & Wang (2018) CDF equation. Assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Draw 100,000 samples from $\mathcal{N}(0, (\sigma^*)^2)$. Assert empirical sample variance is within 3% of $(\sigma^*)^2$. *(Documented explicitly as a software sampler test, NOT a proof of DP.)* |
| **P4** | `test_zero_noise_tree_structure_invariance` | `privacy/differential_privacy.py` | Evaluate clipped booster with $\sigma^* = 0$ (zero-noise). Assert: (a) tree count matches original; (b) all split features and thresholds match original topology exactly; (c) all feature routing assignments match; (d) predictions match Tier 2 identically ($|p_{\text{zero\_noise}} - p_{\text{tier2}}| < 10^{-5}$ for all test samples). |
| **P5** | `test_clipping_leaf_boundary_invariance` | `privacy/clipping.py` | Clamp a synthetic leaf vector that spans $[-5.0, +5.0]$. Assert: (a) values in $[-2.0, +2.0]$ are unmodified; (b) values $> 2.0$ are clamped to exactly $2.0$; (c) values $< -2.0$ are clamped to exactly $-2.0$; (d) no split nodes or tree topology fields are modified. |
| **P6** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` | Perturb booster under highest noise ($\epsilon = 1.0$, $\sigma^* = 1017.57$). Verify: (a) booster loads cleanly into LightGBM C++ engine; (b) produces zero NaN/Inf values; (c) all output probabilities satisfy $0.0 \le p_i \le 1.0$ for all 3,264 test samples. |
| **P7** | `test_conditional_accountant_metadata` | `privacy/conditional_accountant.py` | Instantiate conditional accountant for one client. Assert: (a) $\Delta_2 = 272.76 \pm 0.01$; (b) stored $\epsilon$ value matches input; (c) stored $\sigma^*$ matches solver output; (d) disclaimer string is present in metadata output confirming no global DP guarantee. |
| **P8** | `test_evaluation_pipeline_execution_and_reporting` | `privacy/privacy_evaluator.py` | Execute multi-seed evaluation for Stage 1 (Client 0, $\epsilon = 50.0$, 5 seeds). Assert: (a) all metrics (Accuracy, Recall, Precision, F1, AUC) are generated as valid finite floats; (b) standard deviations and confidence intervals are recorded; (c) no assertion on whether F1 exceeds any threshold — only validity of output format. |

### Key Improvements in v4:
- **P4 strengthened:** Zero-noise test now verifies tree count, complete topology, all split features and thresholds, and routing assignments — not just prediction values.
- **P5 added:** Clipping boundary invariance explicitly verifies that internal tree structure (split nodes) is not modified by the clamping operation.
- **P6 renamed** from P5 for clarity; verifies inference stability under worst-case noise.
- **P7 added:** Tests the renamed `conditional_accountant.py` module and verifies that it records correct metadata and includes the required scope disclaimer.
- **P8** (formerly P7): Removes any forced F1 monotonicity or superiority assertions; validates only metric validity and format.

---

## 5. Explicitly Withdrawn Tests

The following test from v3 has been **formally withdrawn**:

> ~~**P6 (v3): `test_parallel_composition_accounting`** — Verify that accountant applies $\epsilon_{\text{global}} = \max_k(\epsilon_k)$ across disjoint client partitions.~~

**Reason for withdrawal:** As documented in `phase5_mathematical_review_v4.md` (Section 4), the central `StandardScaler` fitted on the full training pool couples client datasets. Because replacing one record in one client partition alters the normalized inputs to all other client partitions, McSherry's Parallel Composition Theorem does not hold. Testing global parallel composition accounting would assert a mathematically unsupported privacy guarantee. This test is withdrawn in accordance with scientific integrity.

---

## 6. Artifact Directory Structure & Integrity Rules

- **Untouched Artifacts (No Modifications Permitted):**
  - `models/baseline/lightgbm_baseline.joblib` (Phase 3 Centralized Baseline)
  - `models/federated/iid/` (Phase 4 IID Boosters — 3 clients)
  - `models/federated/non_iid/` (Phase 4 Non-IID Boosters — 3 clients)
  - `results/metrics/federated_evaluation.json`
- **New Phase 5 Dedicated Artifacts:**
  - Privatized Models: `models/privacy/{iid, non_iid}/`
  - Metrics: `results/metrics/privacy_utility_tradeoff.json`
  - Visualizations: `results/figures/privacy_utility_tradeoff.png`
- **Execution Rule:** No implementation code or test execution will occur until this protocol (v4) is explicitly reviewed and approved.
