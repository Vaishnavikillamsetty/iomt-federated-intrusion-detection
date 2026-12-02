# Phase 5 Test Strategy & Privacy Validation Protocol (v3)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v3)  
**Date:** November 30, 2026  
**Status:** Protocol Revised: Removed Forced Monotonicity, Separated Benchmarks — Awaiting Authorization  

---

## 1. Epistemological Testing Principles

> [!CAUTION]
> **What Software Unit Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy:** Passing a unit test that verifies generated noise has empirical variance $\approx (\sigma^*)^2$ confirms that the software's Gaussian pseudorandom number generator is functioning correctly. **It DOES NOT prove Differential Privacy.** Differential Privacy is a worst-case mathematical guarantee across all possible dataset pairs and output sets.
> 2. **Purpose of Software Tests:** Software tests validate:
>    - Implementation correctness of leaf clamping within $[-C_{\text{leaf}}, +C_{\text{leaf}}]$.
>    - Root-finding numerical convergence for the Analytical Gaussian solver.
>    - Zero-noise identity invariance.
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

## 3. Preliminary Multi-Seed Statistical Methodology

### 3.1 Sample Size & Feasibility Designation
- An initial set of **$M = 5$ independent noise seeds** (`seeds = [42, 43, 44, 45, 46]`) will be used for preliminary feasibility testing.
- **Labeling:** All initial 5-seed metrics will be clearly designated as **"Preliminary Feasibility Findings"**. If stronger statistical conclusions or tighter confidence intervals are required, the seed count can be increased to $M = 20$ or $M = 30$.

### 3.2 Statistical Metrics Reported
For every metric $X \in \{\text{Accuracy}, \text{Recall}, \text{Precision}, \text{F1}, \text{AUC}, \text{FPR}, \text{FNR}\}$, compute:
1. **Sample Mean:** $\bar{X} = \frac{1}{M} \sum_{m=1}^M X_m$
2. **Sample Standard Deviation:** $s_X = \sqrt{\frac{1}{M-1} \sum_{m=1}^M (X_m - \bar{X})^2}$
3. **95% Student's $t$ Confidence Interval:**
   $$\text{CI}_{95} = \left[ \bar{X} - t_{0.025, M-1} \frac{s_X}{\sqrt{M}}, \; \bar{X} + t_{0.025, M-1} \frac{s_X}{\sqrt{M}} \right]$$
4. **Independent-Sample Comparison:**
   Because runs across different $\epsilon$ levels are independent stochastic draws, comparisons between budget regimes will be reported using **independent-sample comparisons (Welch's two-sample $t$-test and Mann-Whitney $U$ test)** rather than paired tests.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

| Test ID | Test Function Name | Focus Component | Exact Assertion / Acceptance Criteria |
| :---: | :--- | :--- | :--- |
| **P1** | `test_leaf_clipping_bounds` | `privacy/clipping.py` | Parse all $L_{\text{total}} = 4,650$ leaves in clipped booster. Assert $\max_l |v_l| \le C_{\text{leaf}}$ for $C_{\text{leaf}} = 2.0$. Zero leaves violate bound. |
| **P2** | `test_analytical_gaussian_solver_accuracy` | `privacy/differential_privacy.py` | Compute $\sigma^*$ via `scipy.optimize.brentq`. Substitute $\sigma^*$ into Balle & Wang (2018) CDF equation. Assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Draw 100,000 samples from $\mathcal{N}(0, (\sigma^*)^2)$. Assert empirical sample variance is within 3% of $(\sigma^*)^2$. *(Documented as software sampler test, not proof of DP).* |
| **P4** | `test_zero_noise_invariance_against_tier2` | `privacy/differential_privacy.py` | Evaluate clipped booster with noise = 0. Assert predictions match the Tier 2 clipped booster identically ($|p_{\text{zero\_noise}} - p_{\text{tier2}}| < 10^{-5}$). |
| **P5** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` | Perturb booster under high noise ($\epsilon = 1.0$). Verify booster loads cleanly into LightGBM C++ engine, produces zero NaN/Inf values, and all output probabilities satisfy $0.0 \le p_i \le 1.0$. |
| **P6** | `test_parallel_composition_accounting` | `privacy/privacy_budget.py` | Verify that accountant applies $\epsilon_{\text{global}} = \max_k(\epsilon_k)$ across disjoint client partitions, confirming parallel composition. |
| **P7** | `test_evaluation_pipeline_execution_and_reporting` | `privacy/privacy_evaluator.py` | Execute multi-seed evaluation across preliminary seeds. Assert that all metrics (Accuracy, Recall, Precision, F1, AUC) are generated as valid finite floats with standard deviations and confidence intervals, without forcing predetermined metric superiority. |

---

## 5. Artifact Directory Structure & Integrity Rules

- **Untouched Artifacts:**
  - `models/baseline/lightgbm_baseline.joblib` (Phase 3 Centralized Baseline)
  - `models/federated/iid/` (Phase 4 IID Boosters)
  - `models/federated/non_iid/` (Phase 4 Non-IID Boosters)
  - `results/metrics/federated_evaluation.json`
- **New Phase 5 Dedicated Artifacts:**
  - Models: `models/privacy/{iid, non_iid}/`
  - Metrics: `results/metrics/privacy_utility_tradeoff.json`
  - Visualizations: `results/figures/privacy_utility_tradeoff.png`
- **Execution Rule:** No implementation code or test execution will occur until this protocol is explicitly reviewed and approved.
