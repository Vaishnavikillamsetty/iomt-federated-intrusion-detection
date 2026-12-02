# Phase 5 Test Strategy & Verification Protocol

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Strategy  
**Date:** November 30, 2026  
**Status:** Verification Protocol Prepared — Awaiting Authorization  

---

## 1. Principles of Empirical Privacy Testing

### 1.1 What Empirical Tests CAN and CANNOT Prove
> [!IMPORTANT]
> **Scientific Integrity Requirement:**
> A software test verifying that generated noise has sample variance $\approx \sigma^2$ confirms **implementation correctness of the Gaussian sampler**, but **DOES NOT prove Differential Privacy**.
> Differential Privacy is a worst-case mathematical property across all possible neighboring datasets and all possible output sets:
> $$\mathbb{P}[\mathcal{M}(D) \in S] \le e^\epsilon \mathbb{P}[\mathcal{M}(D') \in S] + \delta$$
> Software unit tests validate:
> 1. Algorithmic fidelity (clipping bounds are strictly respected).
> 2. Numerical stability (perturbed boosters produce valid probabilities).
> 3. Convergence invariance (zero noise reproduces unperturbed results).
> 4. Statistical trends (higher noise degrades utility on average across multiple random seeds).

---

## 2. Baseline Separation: Three Distinct Benchmarks

To avoid confounding the impact of leaf clipping with the impact of Gaussian noise, the evaluation must separate:

1. **Benchmark 1: Untouched Phase 4 Federated Baseline:**
   - Raw LightGBM boosters, unclipped leaf values, zero noise ($\sigma = 0$).
   - Authoritative Reference: IID F1 = **82.08%**, Non-IID F1 = **75.47%**.
2. **Benchmark 2: Clipped Zero-Noise Baseline ($C_{\text{leaf}} = 2.0$, $\sigma = 0$):**
   - Measures the isolated utility penalty of leaf value clamping without any stochastic perturbation.
   - Verifies whether bounding extreme log-odds values alters probability calibration on benign flows.
3. **Benchmark 3: Clipped + Differentially Perturbed Ensembles ($\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$):**
   - Evaluates the combined effect of clipping and calibrated Gaussian perturbation across privacy budgets.

---

## 3. Redesigned Monotonicity Testing: Multi-Seed Statistical Trends

### 3.1 The Flaw of Strict Monotonicity
In stochastic Differential Privacy, injecting random Gaussian noise $\mathcal{N}(0, \sigma^2)$ into continuous parameters introduces sample variance. In a single run with a single random seed:
- A run with $\epsilon = 5.0$ might randomly perturb an influential leaf toward a favorable threshold, while $\epsilon = 10.0$ might perturb it unfavorably.
- Enforcing strict test assertion `f1(eps=10) >= f1(eps=5)` causes brittle, false-negative test failures that do not reflect statistical reality.

### 3.2 Revised Multi-Seed Statistical Trend Protocol
- For each privacy regime $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, execute the federated ensemble across **$M = 5$ distinct noise seeds** (`seeds = [42, 43, 44, 45, 46]`).
- Compute mean and standard deviation: $\mu_{\text{F1}}(\epsilon)$, $\sigma_{\text{F1}}(\epsilon)$.
- Test Assertion:
  $$\mu_{\text{F1}}(\epsilon = 1.0) < \mu_{\text{F1}}(\epsilon = 50.0)$$
  Verify statistically significant degradation under high noise ($\epsilon = 1.0$) relative to relaxed noise ($\epsilon = 50.0$), allowing natural stochastic variance across intermediate budgets.

---

## 4. Planned Unit Test Suite (`tests/test_privacy.py`)

| Test ID | Test Function Name | Tested Component | Success Criteria |
| :---: | :--- | :--- | :--- |
| **T1** | `test_leaf_clipping_bounds` | `privacy/clipping.py` | 100% of parsed leaf values in clipped boosters satisfy $-C \le v_l \le +C$ for $C = 2.0$. No leaf exceeds bound. |
| **T2** | `test_analytical_gaussian_solver` | `privacy/differential_privacy.py` | Analytical Gaussian solver produces exact $\sigma^*$ satisfying Balle & Wang (2018) CDF equation within $10^{-6}$ tolerance. |
| **T3** | `test_sampler_variance_calibration` | `privacy/differential_privacy.py` | Empirical sample variance of 100,000 generated noise draws matches theoretical $(\sigma^*)^2$ within 3% relative error. |
| **T4** | `test_zero_noise_invariance` | `privacy/differential_privacy.py` | Setting noise=0 on clipped booster produces predictions identical to the unperturbed booster within $10^{-5}$ tolerance. |
| **T5** | `test_perturbed_booster_inference_stability` | `privacy/differential_privacy.py` | Perturbed boosters load cleanly into LightGBM C++ engine, parse without syntax errors, and output valid probabilities $[0.0, 1.0]$ across all test records. |
| **T6** | `test_privacy_accountant_composition` | `privacy/privacy_budget.py` | Verifies that Parallel Composition over 3 clients yields $\epsilon_{\text{global}} = \max(\epsilon_k)$, and Sequential Composition correctly scales with $T$ trees. |
| **T7** | `test_multi_seed_utility_trend` | `privacy/privacy_evaluator.py` | Verifies that average attack F1-score across 5 seeds at $\epsilon = 50.0$ is strictly greater than average attack F1 at $\epsilon = 1.0$. |

---

## 5. Deliverables & Artifact Integrity

- Tests will be implemented in `tests/test_privacy.py`.
- Experimental results will be saved to:
  - `results/metrics/privacy_utility_tradeoff.json`
  - `results/figures/privacy_utility_tradeoff.png`
- **Integrity Rule:** Phase 4 centralized and federated artifacts in `models/baseline/` and `models/federated/` will remain completely unmodified. Privacy-perturbed models will be saved in a dedicated directory: `models/privacy/`.
