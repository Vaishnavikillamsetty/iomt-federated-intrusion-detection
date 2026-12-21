# Phase 5 Test Strategy & Privacy Validation Protocol (v2)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol (v2)  
**Date:** November 30, 2026  
**Status:** Protocol Revised with Rigorous Statistical Methodology — Awaiting Authorization  

---

## 1. Core Testing Principles & Epistemological Boundaries

> [!CAUTION]
> **What Software Unit Tests CANNOT Prove:**
> Passing a unit test that verifies generated noise has empirical variance $\approx (\sigma^*)^2$ confirms that the software's Gaussian pseudorandom number generator is functioning correctly. **It DOES NOT prove Differential Privacy.**
> Differential Privacy is a worst-case mathematical bound across all possible input pairs and output sets.
> Software tests validate:
> 1. Correct bounding of leaf parameters within the target interval $[-C_{\text{leaf}}, +C_{\text{leaf}}]$.
> 2. Numerical convergence of the Analytical Gaussian root-finding solver.
> 3. Zero-noise identity invariance.
> 4. Model inference stability and probability range validity $[0.0, 1.0]$.
> 5. Statistical degradation trends across multi-seed privacy budget sweeps.

---

## 2. Three-Tier Benchmark Separation

To isolate confounding variables (clipping distortion vs. Gaussian noise disruption), the testing protocol establishes **three separate evaluation tiers**:

```text
+-----------------------------------------------------------------------------------------------+
|                                  THREE-TIER EVALUATION PROTOCOL                                |
+------------------------------------+----------------------------------+-----------------------+
| TIER 1: Untouched Phase 4 Baseline | TIER 2: Clipped Zero-Noise Model | TIER 3: Noisy Ensembles|
| (Unclipped, Noise = 0)             | (Clipped C=2.0, Noise = 0)       | (Clipped C=2.0, eps)  |
+------------------------------------+----------------------------------+-----------------------+
| Measures original unregularized    | Isolates the deterministic       | Measures the pure     |
| federated performance.             | distortion of clamping extreme   | stochastic impact of  |
| Authoritative WUSTL Test:          | log-odds without any noise.      | Gaussian noise across |
| - IID F1: 82.08%                   | Directly compared against        | eps in {1, 5, 10, 50} |
| - Non-IID F1: 75.47%               | Tier 1 to measure clipping loss. | across 5 seeds.       |
+------------------------------------+----------------------------------+-----------------------+
```

### Protocol Requirements:
1. **Tier 1 vs. Tier 2 Comparison:**
   Evaluate Tier 2 against Tier 1 to quantify the exact "Clipping Distortion Penalty" on F1-score and calibration.
2. **Tier 2 vs. Tier 3 Comparison:**
   Evaluate Tier 3 models directly against Tier 2 (the identical clipped booster before noise) to measure the pure effect of Gaussian noise addition.

---

## 3. Multi-Seed Statistical Methodology (Replacing Strict Monotonicity)

### 3.1 The Flaw of Single-Run Monotonicity Checks
Injecting random Gaussian noise into continuous tree parameters introduces stochastic variation. In a single evaluation with one random seed, an individual run at $\epsilon = 5.0$ can occasionally score slightly higher than $\epsilon = 10.0$ due to favorable random perturbations. Enforcing strict assertion `assert f1(eps=10) >= f1(eps=5)` is scientifically invalid and causes brittle test failures.

### 3.2 Revised Statistical Evaluation Protocol
1. **Repeated Seeds:** Execute $M = 5$ independent evaluation runs for each budget regime ($\text{seeds} \in \{42, 43, 44, 45, 46\}$).
2. **Descriptive Statistics:** For every metric $X \in \{\text{Accuracy}, \text{Recall}, \text{Precision}, \text{F1}, \text{AUC}\}$, compute:
   - Sample Mean: $\bar{X} = \frac{1}{M} \sum_{m=1}^M X_m$
   - Sample Standard Deviation: $s_X = \sqrt{\frac{1}{M-1} \sum_{m=1}^M (X_m - \bar{X})^2}$
   - 95% Student's $t$ Confidence Interval:
     $$\text{CI}_{95} = \left[ \bar{X} - t_{0.025, M-1} \frac{s_X}{\sqrt{M}}, \; \bar{X} + t_{0.025, M-1} \frac{s_X}{\sqrt{M}} \right]$$
3. **Statistical Trend Hypothesis Test:**
   Verify that high privacy ($\epsilon = 1.0$) produces a statistically significant reduction in mean attack F1 relative to relaxed privacy ($\epsilon = 50.0$) using a one-tailed paired $t$-test ($p < 0.05$).

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

| Test ID | Test Function Name | Focus Component | Exact Assertion / Acceptance Criteria |
| :---: | :--- | :--- | :--- |
| **P1** | `test_leaf_clipping_bounds` | `privacy/clipping.py` | Parse all $L_{\text{total}}$ leaves in clipped booster. Assert $\max_l |v_l| \le C_{\text{leaf}}$ for $C_{\text{leaf}} = 2.0$. Zero leaves violate bound. |
| **P2** | `test_analytical_gaussian_solver_accuracy` | `privacy/differential_privacy.py` | Compute $\sigma^*$ via `scipy.optimize.brentq`. Substitute $\sigma^*$ into Balle & Wang (2018) CDF equation. Assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$. |
| **P3** | `test_noise_sampler_software_fidelity` | `privacy/differential_privacy.py` | Draw 100,000 samples from $\mathcal{N}(0, (\sigma^*)^2)$. Assert empirical sample variance is within 3% of $(\sigma^*)^2$. *(Documented as software test, not proof of DP).* |
| **P4** | `test_zero_noise_invariance_against_tier2` | `privacy/differential_privacy.py` | Evaluate clipped booster with noise = 0. Assert predictions match the Tier 2 clipped booster identically ($|p_{\text{zero\_noise}} - p_{\text{tier2}}| < 10^{-5}$). |
| **P5** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` | Perturb booster under high noise ($\epsilon = 1.0$). Verify booster loads cleanly into LightGBM C++ engine, produces zero NaN/Inf values, and all output probabilities satisfy $0.0 \le p_i \le 1.0$. |
| **P6** | `test_parallel_composition_accounting` | `privacy/privacy_budget.py` | Verify that accountant applies $\epsilon_{\text{global}} = \max_k(\epsilon_k)$ across disjoint client partitions, confirming parallel composition. |
| **P7** | `test_statistical_privacy_utility_trend` | `privacy/privacy_evaluator.py` | Verify across 5 seeds that mean attack F1 at $\epsilon = 50.0$ is strictly greater than mean attack F1 at $\epsilon = 1.0$ ($\bar{\text{F1}}_{50} > \bar{\text{F1}}_{1}$). |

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
