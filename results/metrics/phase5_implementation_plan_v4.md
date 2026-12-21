# Phase 5 Implementation Plan (v4): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v4)  
**Date:** November 30, 2026  
**Status:** Incorporating Conservative Sensitivity, Actual Noise Magnitudes, and Feasibility Pre-Check — Awaiting Approval  

---

## 1. Project Framing & Scope Disclaimers

### 1.1 Formal Classification
In accordance with our mathematical audit, this phase is designated strictly as:
> **"Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"**

- **Nominal Epsilon:** In this plan, $\epsilon$ represents a **nominal noise-calibration parameter** derived from the Analytical Gaussian Mechanism under the mathematical assumption of a fixed, public tree topology.
- **No Claim of Formal Model-Level DP:** The actual LightGBM tree structures, split features, and split thresholds are derived from private local training data without noise. Therefore, this mechanism **DOES NOT establish record-level Differential Privacy for the complete released model**.
- **Conditional Sensitivity:** The bound $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ is valid **strictly conditioned on fixed public tree topology**. It does not establish an end-to-end privacy guarantee for the complete model artifact.
- **Protected Entity:** Individual **network-flow records** ($x_i, y_i$). It does **not** provide patient-level privacy across longitudinal multi-packet streams.

---

## 2. Option Comparison: Model-Level DP vs. Leaf Perturbation

| Dimension | Option A: Formally Differentially Private Tree Learner (DP-GBDT) | Option B: Empirical Leaf Clipping & Gaussian Perturbation |
| :--- | :--- | :--- |
| **Privacy Guarantee** | **Formal Model-Level $(\epsilon, \delta)$-DP** for the entire model artifact (splits and leaves). | **Conditional Leaf-Output Privacy** (conditioned on fixed public tree topology). |
| **Information Protected** | Split features, split thresholds, tree depth, and leaf outputs. | Terminal leaf prediction values only. |
| **Information Exposed** | Only DP sanitized parameters $(\epsilon, \delta)$ and feature metadata. | Split features (e.g. `Heart_rate`), exact thresholds (e.g. `115.5`), and tree branching paths. |
| **Noise Mechanisms** | **Exponential Mechanism** on split histograms + **Gaussian Mechanism** on leaves. | **Analytical Gaussian Mechanism** applied to the complete clipped leaf vector. |
| **Adjacency Model** | Record-level: $|D \triangle D'| = 1$. | Record-level Replace-One Adjacency ($|D| = |D'| = N$). |
| **Computational Feasibility** | Requires custom C++/Cython engine to evaluate exponential mechanism probabilities at every split candidate. | Fully compatible with LightGBM C++ engine, Python virtual environment, and Flower simulation harness. |
| **Detection Utility** | Noisy split selection in continuous biometric/network telemetry causes severe tree misalignment, significantly degrading detection metrics. | Optimal split boundaries are preserved; leaf perturbation tests the effect of bounded output noise. |

---

## 3. Actual Empirical Leaf Statistics & Noise Magnitude Pre-Evaluation

Before running large sweeps, we evaluated the actual LightGBM client boosters from Phase 4:
- **Actual Leaf Count:** $T = 150$ trees, $L = 31$ leaves per tree $\implies L_{\text{total}} = \mathbf{4,650}$ leaves per client booster.
- **Actual Leaf Signal Distribution:**
  - Client 0: Range $[-0.237, +0.175]$, Mean: $-0.009$, **Standard Deviation: $0.050$**
  - Client 1: Range $[-0.394, +0.160]$, Mean: $-0.009$, **Standard Deviation: $0.052$**
  - Client 2: Range $[-0.107, +0.185]$, Mean: $-0.009$, **Standard Deviation: $0.051$**
- **Conservative Sensitivity ($\Delta_2$):**
  $$\Delta_2 = 2 \cdot C_{\text{leaf}} \cdot \sqrt{L_{\text{total}}} = 2 \times 2.0 \times \sqrt{4,650} = \mathbf{272.76}$$
- **Exact Analytical Gaussian Noise Scales ($\delta = 10^{-5}$):**
  - Nominal $\epsilon = 1.0 \implies \sigma^* = \mathbf{1,017.57}$ ($20,351 \times$ leaf signal standard deviation)
  - Nominal $\epsilon = 5.0 \implies \sigma^* = \mathbf{243.27}$ ($4,865 \times$ leaf signal standard deviation)
  - Nominal $\epsilon = 10.0 \implies \sigma^* = \mathbf{136.35}$ ($2,727 \times$ leaf signal standard deviation)
  - Nominal $\epsilon = 50.0 \implies \sigma^* = \mathbf{40.85}$ ($817 \times$ leaf signal standard deviation)

> [!WARNING]
> **Scientific Integrity Requirement (Feasibility Pre-Check):**
> Because the noise scale $\sigma^*$ is hundreds to thousands of times larger than the true leaf signal ($\text{std} \approx 0.05$), we do **NOT** assume that F1 will remain high.
> We will execute a **preliminary feasibility test** with $M=5$ seeds. If the noise completely randomizes predictions and destroys utility, **we will report this result honestly** in the dissertation rather than manipulating sensitivity bounds or shrinking noise arbitrarily to obtain artificial metrics.

---

## 4. Multi-Client Parallel Composition Assumptions

- **Parallel Composition Guarantee:**
  Parallel composition ($\epsilon_{\text{global}} = \max_k \epsilon_k$) holds **strictly when partition assignment is independent of private data values**.
- **Audit Finding:**
  - In our **IID partitioner**, client assignment is determined strictly by fixed row indices (shuffled with seed 42). Replacing a record does not change any other record's client assignment. **Parallel composition holds for the IID setup.**
  - In our **Non-IID partitioner**, client assignment grouped records by `Attack_Category`. Under replace-one adjacency, replacing a record with one of a different class could shift partition boundaries. We document this partition-assignment sensitivity as a formal limitation.

---

## 5. Proposed Module Architecture (`privacy/`)

```text
privacy/
├── __init__.py
├── clipping.py              # Leaf extraction, clamping to [-C, +C], and L_total calculation
├── differential_privacy.py  # Analytical Gaussian Mechanism solver and vector perturbation
├── privacy_budget.py        # Privacy accountant tracking nominal (epsilon, delta) under parallel composition
└── privacy_evaluator.py     # Multi-seed experimental harness for privacy-utility evaluation
```

---

## 6. Implementation Workflow

1. **Step 1: Leaf Extraction & Bounded Clamping (`privacy/clipping.py`)**
   - Parse all $L_{\text{total}} = 4,650$ terminal leaf outputs from client boosters.
   - Clamp values to $[-C_{\text{leaf}}, +C_{\text{leaf}}]$ with $C_{\text{leaf}} = 2.0$.
   - Calculate exact $\Delta_2 = 2 \cdot C_{\text{leaf}} \cdot \sqrt{L_{\text{total}}} = 272.76$.
2. **Step 2: Analytical Gaussian Noise Calibration (`privacy/differential_privacy.py`)**
   - Solve for $\sigma^*(\Delta_2, \epsilon, \delta)$ using Balle & Wang (2018) error function root-finding via `scipy.optimize.brentq`.
   - Sample $\mathbf{\xi} \sim \mathcal{N}(0, (\sigma^*)^2 \mathbf{I}_{L_{\text{total}}})$.
   - Add $\mathbf{\xi}$ to clipped vector $\tilde{\mathbf{v}}$ and reconstruct privatized `lgb.Booster`.
3. **Step 3: Multi-Seed Statistical Evaluation (`privacy/privacy_evaluator.py`)**
   - Evaluate across 5 random noise seeds (`seeds = [42, 43, 44, 45, 46]`) for nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and $\epsilon = \infty$.
   - Compare:
     - Tier 1: Untouched Phase 4 baseline (unclipped, noise = 0).
     - Tier 2: Clipped zero-noise baseline ($C_{\text{leaf}} = 2.0$, noise = 0).
     - Tier 3: Clipped + noisy ensembles across nominal $\epsilon$.
   - Record Mean, Standard Deviation, and 95% Confidence Intervals for Accuracy, Recall, Precision, Attack F1, and ROC-AUC.
4. **Step 4: Non-Destructive Artifact Storage**
   - Save models to `models/privacy/{iid, non_iid}/`.
   - Save metrics to `results/metrics/privacy_utility_tradeoff.json`.
   - Save figure to `results/figures/privacy_utility_tradeoff.png`.

---

## 7. Stop Condition & Approval

**No code will be written until this revised plan (v4), the mathematical review (v3), and the test strategy (v3) have been reviewed and approved.**
