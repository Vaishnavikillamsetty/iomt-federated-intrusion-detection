# Phase 5 Implementation Plan: Privacy-Preserving Federated IoMT Intrusion Detection

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Proposed Phase:** Phase 5 — Differential Privacy & Privacy-Utility Trade-off Evaluation  
**Status:** Plan Prepared — Awaiting User Approval Before Execution  

---

## 1. Overview & Research Objectives

In Phase 4, we demonstrated that client raw data remains localized on simulated IoMT devices, but transmitting serialized LightGBM tree boosters exposes split features, split thresholds, and terminal leaf outputs.

**Phase 5 Objective:**
Implement a mathematically grounded, reproducible privacy mechanism that:
1. Bounds the sensitivity of local client model outputs via leaf-value clipping.
2. Injects calibrated Gaussian noise based on $(\epsilon, \delta)$ differential privacy formulas.
3. Tracks formal privacy budgets with an analytical accountant.
4. Empirically quantifies the **Privacy-Utility Trade-off** across a range of privacy regimes ($\epsilon \in \{1.0, 5.0, 10.0, 50.0, \infty\}$).
5. Documents the exact boundary between leaf-output perturbation and full model-level differential privacy.

---

## 2. Proposed Modules & File Architecture

All privacy modules will be housed under the existing `privacy/` directory:

```text
IoMT_Intrusion_Detection/
├── privacy/
│   ├── __init__.py
│   ├── clipping.py              # Leaf-value distribution analysis and sensitivity clamping
│   ├── differential_privacy.py  # Gaussian perturbation engine with sensitivity-calibrated noise
│   ├── privacy_budget.py        # Privacy accountant tracking (epsilon, delta) across clients and rounds
│   └── privacy_evaluator.py     # Evaluation harness executing privacy-utility trade-off sweep
│
└── tests/
    └── test_privacy.py          # Unit tests verifying clipping bounds, noise calibration, and accounting
```

---

## 3. Mathematical Foundations & Algorithms

### A. Sensitivity Derivation & Leaf Clipping (`privacy/clipping.py`)
In LightGBM binary classification, leaf values represent raw log-odds updates:
$$\text{leaf\_value} = \frac{-\sum g_i}{\sum h_i + \lambda}$$
Unregularized or outlier leaves can take large values (e.g. $|v| > 5.0$). 
- We compute empirical leaf distributions and clamp all terminal leaf outputs to a symmetric bound:
  $$\tilde{v} = \text{clip}(v, -C_{\text{leaf}}, +C_{\text{leaf}})$$
- **Bounded Sensitivity:** Under record-level adjacency, altering one record changes a leaf output by at most:
  $$\Delta_{\text{leaf}} = \frac{2 \cdot C_{\text{leaf}}}{\lambda + 1}$$
  With default LightGBM $L_2$ regularization $\lambda = 0.0$ and clipping threshold $C_{\text{leaf}} = 2.0$, global leaf sensitivity is bounded by $\Delta_{\text{leaf}} \le 2 \cdot C_{\text{leaf}}$.

### B. Calibrated Gaussian Noise (`privacy/differential_privacy.py`)
To achieve $(\epsilon, \delta)$-Differential Privacy on leaf updates:
- For fixed $\delta = 10^{-5}$ ($< \frac{1}{N}$ where $N = 13,054$):
  $$\sigma = \frac{\Delta_{\text{leaf}} \cdot \sqrt{2 \ln(1.25 / \delta)}}{\epsilon}$$
- Each leaf value in the LightGBM booster string is perturbed:
  $$v_{\text{private}} = \tilde{v} + \mathcal{N}(0, \sigma^2)$$

### C. Privacy Accountant (`privacy/privacy_budget.py`)
- Tracks per-client and global privacy consumption across trees and rounds.
- Compares simple composition against advanced composition:
  $$\epsilon_{\text{total}} = k \cdot \epsilon_{\text{round}} \quad \text{vs.} \quad \epsilon_{\text{comp}}(\delta') = \sqrt{2 k \ln(1/\delta')} \cdot \epsilon_{\text{round}} + k \epsilon_{\text{round}}(e^{\epsilon_{\text{round}}} - 1)$$

---

## 4. Experimental Design: Privacy-Utility Trade-off

We will evaluate the global federated ensemble across **5 distinct privacy budgets**:

| Regime | Epsilon ($\epsilon$) | Delta ($\delta$) | Expected Noise ($\sigma$) | Theoretical Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **High Privacy** | **1.0** | $10^{-5}$ | High noise | Strict privacy guarantee; noticeable utility drop |
| **Moderate Privacy**| **5.0** | $10^{-5}$ | Medium noise | Standard operational trade-off in healthcare benchmarks |
| **Relaxed Privacy** | **10.0**| $10^{-5}$ | Low noise | Near-baseline accuracy with light output sanitization |
| **Very Relaxed** | **50.0**| $10^{-5}$ | Minimal noise| Baseline validation check |
| **No Noise** | **$\infty$** | $0$ | $\sigma = 0$ | Baseline convergence test (must match Phase 4 exactly) |

For each $\epsilon$, we measure:
- Accuracy
- Attack Precision
- Attack Recall
- Attack F1-Score
- ROC-AUC
- False Positive Rate (FPR) and False Negative Rate (FNR)
- Latency per sample

---

## 5. Required Dependencies

All required libraries are already installed in `.venv`:
- `numpy >= 1.24.0` (Gaussian sampling and tensor operations)
- `lightgbm >= 4.7.0` (Booster parsing and string manipulation)
- `scipy >= 1.15.0` (Statistical functions and privacy accountant bounds)
- `scikit-learn >= 1.7.0` (Classification metrics)
- `matplotlib` & `seaborn` (Trade-off curves)

No new external packages or requirements are needed.

---

## 6. Required Validation Unit Tests (`tests/test_privacy.py`)

1. **`test_leaf_clipping_bounds`:** Verify that 100% of leaf values in perturbed boosters satisfy $-C \le v \le +C$.
2. **`test_noise_calibration`:** Verify that the empirical variance of generated perturbations matches theoretical $\sigma^2$ within 5% tolerance across 100,000 samples.
3. **`test_zero_noise_invariance`:** Verify that setting $\epsilon = \infty$ (noise = 0) reproduces Phase 4 test metrics exactly down to 6 decimal places.
4. **`test_privacy_utility_monotonicity`:** Verify that as $\epsilon$ increases from $1.0 \to \infty$, F1-score monotonically improves or stabilizes.
5. **`test_model_inference_stability`:** Verify that perturbed booster strings load successfully and produce valid probability distributions $[0.0, 1.0]$.

---

## 7. Expected Deliverables of Phase 5

1. Production-ready `privacy/` package (`clipping.py`, `differential_privacy.py`, `privacy_budget.py`, `privacy_evaluator.py`).
2. Unit test suite `tests/test_privacy.py`.
3. Metrics file: `results/metrics/privacy_utility_tradeoff.json`.
4. Publication figure: `results/figures/privacy_utility_tradeoff.png` (plotting $\epsilon$ vs. F1-Score and ROC-AUC).
5. Comprehensive Phase 5 report documenting the empirical trade-off and research limitations.

---

## 8. Explicit Stop Condition

**As instructed, I will NOT begin coding Phase 5 until you have reviewed this plan and given explicit approval.**
