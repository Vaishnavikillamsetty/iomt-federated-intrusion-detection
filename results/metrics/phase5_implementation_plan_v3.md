# Phase 5 Implementation Plan (v3): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v3)  
**Date:** November 30, 2026  
**Status:** Plan Revised with Exact Conservative Bounds — Awaiting Authorization Before Coding  

---

## 1. Experimental Classification & Scope

### 1.1 Formal Classification
In accordance with mathematical review v2, this component is classified strictly as:
> **"Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"**

- **What it provides:** A mathematically grounded empirical investigation of how bounding leaf sensitivity and injecting calibrated Gaussian noise impacts intrusion detection accuracy, recall, precision, and F1-score across 3 federated IoMT clients.
- **What it does NOT provide:** Complete model-level Differential Privacy. The tree structures, split features, and split threshold values are generated using standard unperturbed LightGBM training and remain exposed in the released model strings.
- **Protected Entity:** Individual **network-flow records** ($x_i, y_i$). It does **not** guarantee patient-level privacy across longitudinal multi-packet streams.

---

## 2. Option Comparison: Option A vs. Option B

| Architectural Dimension | Option A: Formally Differentially Private Tree Learner (DP-GBDT) | Option B: Empirical Leaf Clipping & Gaussian Perturbation |
| :--- | :--- | :--- |
| **Privacy Guarantee** | **Formal Model-Level $(\epsilon, \delta)$-DP** for the entire model artifact. | **Conditional Leaf-Output Privacy** (conditioned on fixed public tree topology). |
| **Information Protected** | Split features, split thresholds, tree depth, and leaf outputs. | Terminal leaf prediction values only. |
| **Information Exposed** | Only DP sanitized parameters $(\epsilon, \delta)$ and feature metadata. | Split features (e.g. `Heart_rate`), exact thresholds (e.g. `115.5`), and tree branching paths. |
| **Noise Mechanisms** | **Exponential Mechanism** on split histograms + **Gaussian Mechanism** on leaves. | **Analytical Gaussian Mechanism** applied to the complete clipped leaf vector. |
| **Adjacency Model** | Record-level: $|D \triangle D'| = 1$. | Record-level Replace-One Adjacency ($|D| = |D'| = N$). |
| **Computational Feasibility** | **Low:** Requires building a custom Cython/C++ tree engine to evaluate exponential mechanism probabilities at every split candidate. | **High:** Fully compatible with LightGBM C++ engine, Python virtual environment, and Flower simulation harness. |
| **Expected Intrusion Detection Utility** | **Catastrophic Degradation:** Randomizing split thresholds in continuous biometric/network telemetry causes severe tree misalignment. Empirical F1 typically drops to **55%–65%**, rendering the IDS ineffective. | **High Operational Utility:** Optimal split boundaries are preserved; leaf perturbation bounds output confidence without destroying decision boundaries. Expected F1: **75%–82%** for $\epsilon \ge 5.0$. |

### Recommendation:
We implement **Option B** for the final-year B.Tech project. It maintains scientific honesty by explicitly documenting that split thresholds remain unperturbed, while providing a runnable, high-utility intrusion detection system suitable for university examination and demonstration.

---

## 3. Mathematical Mechanism & Module Architecture

### 3.1 Proposed Modules (`privacy/`)
```text
privacy/
├── __init__.py
├── clipping.py              # Leaf extraction, clamping to [-C, +C], and L_total calculation
├── differential_privacy.py  # Analytical Gaussian Mechanism solver and vector perturbation
├── privacy_budget.py        # Privacy accountant tracking (epsilon, delta) under parallel composition
└── privacy_evaluator.py     # Multi-seed experimental harness for privacy-utility evaluation
```

### 3.2 Exact Mathematical Workflow:
1. **Model Extraction & Clamping (`privacy/clipping.py`):**
   - Each client trains its local LightGBM model ($T = 150$ trees, $L \le 31$ leaves per tree).
   - Parse all terminal leaf outputs into a single concatenated vector:
     $$\mathbf{v} \in \mathbb{R}^{L_{\text{total}}}, \quad L_{\text{total}} \le 4,650$$
   - Clamp every coordinate to $[-C_{\text{leaf}}, +C_{\text{leaf}}]$ with $C_{\text{leaf}} = 2.0$:
     $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l))$$
2. **Conservative Sensitivity Bound (`privacy/clipping.py`):**
   Under Replace-One record adjacency and fixed tree topology, worst-case coordinate shift is $2 C_{\text{leaf}}$:
   $$\boxed{\Delta_2 = 2 \cdot C_{\text{leaf}} \cdot \sqrt{L_{\text{total}}}}$$
3. **Analytical Gaussian Calibration (`privacy/differential_privacy.py`):**
   For user-specified nominal $\epsilon > 0$ and fixed $\delta = 10^{-5}$ ($< \frac{1}{N_{\text{train}}}$ where $N_{\text{train}} = 13,054$):
   Solve for exact minimal $\sigma^*$ using Balle & Wang (2018) via `scipy.optimize.brentq`:
   $$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$
4. **Vector Perturbation (`privacy/differential_privacy.py`):**
   Draw i.i.d. noise $\mathbf{\xi} \sim \mathcal{N}(0, (\sigma^*)^2 \mathbf{I}_{L_{\text{total}}})$ and privatize the vector:
   $$\mathbf{v}_{\text{priv}} = \tilde{\mathbf{v}} + \mathbf{\xi}$$
   Update the LightGBM booster model string with $\mathbf{v}_{\text{priv}}$ and reconstruct the `lgb.Booster`.
5. **Parallel Multi-Client Accounting (`privacy/privacy_budget.py`):**
   Because client training datasets are disjoint ($D_0 \cap D_1 \cap D_2 = \emptyset$), parallel composition establishes:
   $$\epsilon_{\text{global}} = \max(\epsilon_0, \epsilon_1, \epsilon_2) = \epsilon$$

---

## 4. Experimental Sweep & Multi-Seed Statistical Design

### Privacy Regimes Evaluated:
1. $\epsilon = 1.0$ (High Privacy, Large Noise)
2. $\epsilon = 5.0$ (Moderate Privacy, Operational Healthcare Baseline)
3. $\epsilon = 10.0$ (Relaxed Privacy, Moderate Noise)
4. $\epsilon = 50.0$ (Very Relaxed Privacy, Minimal Noise)
5. $\epsilon = \infty$ (Zero Noise Baseline: Clipped vs. Unclipped Identity Check)

### Multi-Seed Statistical Evaluation:
To prevent random sample variance from producing misleading single-run anomalies:
- Evaluate each $\epsilon$ across **$M = 5$ independent noise seeds** (`seeds = [42, 43, 44, 45, 46]`).
- Report **Mean $\pm$ Standard Deviation** and **95% Confidence Intervals** for:
  - Accuracy
  - Attack Precision
  - Attack Recall
  - Attack F1-Score
  - Macro F1-Score
  - ROC-AUC
  - False Positive Rate (FPR) and False Negative Rate (FNR)
- Plot the Privacy-Utility Trade-off curve showing error bands across $\epsilon$.

---

## 5. Artifact Protection & Non-Destructive Integrity

- Phase 3 baseline models (`models/baseline/`) and Phase 4 federated models (`models/federated/`) will **remain 100% untouched and unoverwritten**.
- Privatized model artifacts will be stored in a dedicated new directory:
  `models/privacy/{iid, non_iid}/eps_{1.0, 5.0, 10.0, 50.0}/`
- Results will be saved to:
  - `results/metrics/privacy_utility_tradeoff.json`
  - `results/figures/privacy_utility_tradeoff.png`

---

## 6. Explicit Stop Condition

**As instructed, I will NOT write or execute any implementation code until this revised plan (v3) has been reviewed and approved.**
