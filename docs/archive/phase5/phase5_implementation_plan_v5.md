# Phase 5 Implementation Plan (v5): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v5)  
**Date:** November 30, 2026  
**Status:** Incorporating Scaler Audit, Withdrawn Parallel Composition, Conditional Accountant, and Staged Feasibility Procedure — Awaiting Final Approval  

---

## 1. Project Framing & Scope Disclaimers

### 1.1 Formal Classification
In accordance with our rigorous mathematical audit, this phase is designated strictly as:
> **"Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"**

- **Nominal Epsilon:** In this plan, $\epsilon$ represents a **nominal noise-calibration parameter** derived from the Analytical Gaussian Mechanism under the mathematical assumption of a fixed, public tree topology.
- **No Claim of Formal Model-Level DP:** The actual LightGBM tree structures, split features, and split thresholds are learned greedily from private local training data without differential privacy noise. Therefore, this mechanism **DOES NOT establish record-level Differential Privacy for the complete released model**.
- **Conditional Sensitivity:** The bound $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ is valid **strictly conditioned on fixed public tree topology**. It does not establish an end-to-end privacy guarantee for the complete model artifact.
- **Protected Entity:** Individual **network-flow records** ($x_i, y_i$). It does **not** provide patient-level privacy across longitudinal multi-packet streams.
- **No Unwarranted F1 Assertions:** We make **no speculative claims or predetermined assertions** regarding resulting F1-score ranges (e.g. no claims of 75–82% or 55–68%). The empirical degradation caused by noise will be evaluated and reported transparently.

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

## 3. Empirical Leaf Statistics & Noise Magnitude Pre-Evaluation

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
> **Signal-to-Noise Ratio (SNR) Reality:**
> The noise scale $\sigma^*$ is hundreds to thousands of times larger than the true leaf signal ($\text{std} \approx 0.05$).
> We do **NOT** assume that F1 will remain high. We execute the experiment scientifically and report the true empirical degradation honestly.

---

## 4. Scaler Coupling & Withdrawal of Global Parallel Composition

As documented in `phase5_mathematical_review_v4.md`:
1. **Coupling Mechanism:** `StandardScaler` was fitted centrally on the entire training pool ($N = 13,054$) in `data_processing/preprocess.py`. Replacing one record changes $\mu_j$ and $\sigma_j$, which alters the normalized inputs to all clients.
2. **Breakdown of Composition:** Because client inputs are coupled through the centralized scaler, McSherry's Parallel Composition Theorem does not hold.
3. **Formal Withdrawal:** We formally withdraw any claim of an end-to-end global parallel-composition privacy budget $\epsilon_{\text{global}} = \max_k \epsilon_k$.
4. **Scope of Accounting:** We track $\epsilon$ strictly as a local conditional noise-calibration parameter for each client's individual leaf vector.

---

## 5. Proposed Module Architecture (`privacy/`)

```text
privacy/
├── __init__.py
├── clipping.py                 # Leaf extraction, clamping to [-C, +C], and L_total calculation
├── differential_privacy.py     # Analytical Gaussian Mechanism solver and CRN vector perturbation
├── conditional_accountant.py   # Tracks conditional leaf noise parameters and nominal calibration metadata
└── privacy_evaluator.py        # Multi-seed experimental harness for privacy-utility evaluation
```

### Module Responsibilities:
1. **`privacy/clipping.py`:**
   - Extracts all $L_{\text{total}} = 4,650$ terminal leaf outputs from client boosters using LightGBM model JSON/string representation.
   - Clamps values to $[-C_{\text{leaf}}, +C_{\text{leaf}}]$ with $C_{\text{leaf}} = 2.0$.
   - Verifies structural invariance: internal split features, thresholds, and tree branching logic remain strictly unmodified.
2. **`privacy/differential_privacy.py`:**
   - Implements Balle & Wang (2018) Analytical Gaussian Mechanism solver using `scipy.optimize.brentq`.
   - Generates perturbations using **Common Random Numbers (CRN)**: samples fixed standard Gaussian base vector $\mathbf{Z}_s \sim \mathcal{N}(0, \mathbf{I})$ per seed $s$, scaled by $\sigma^*(\epsilon)$.
   - Injects noise into the clamped leaf vector and reconstructs privatized `lgb.Booster`.
3. **`privacy/conditional_accountant.py`:**
   - Records metadata for each experiment: client ID, leaf count $L_{\text{total}}$, clipping threshold $C_{\text{leaf}}$, calculated sensitivity $\Delta_2$, nominal $\epsilon$, $\delta$, and exact noise scale $\sigma^*$.
   - **Explicitly disclaims** global model-level DP accounting and tracks only conditional local noise calibration parameters.
4. **`privacy/privacy_evaluator.py`:**
   - Implements the Staged Feasibility Procedure.
   - Evaluates models on held-out test data (3,264 rows) across the three benchmark tiers.
   - Computes statistical summaries (Mean, Std, 95% CI) and paired differences ($\Delta_{\text{F1}}$).

---

## 6. Staged Feasibility Procedure

To avoid wasteful computation and ensure transparent validation, Phase 5 will be executed in **two strictly staged phases**:

```text
+---------------------------------------------------------------------------------------------------+
|                                  STAGED FEASIBILITY PROCEDURE                                     |
+-----------------------------------------------------------------+---------------------------------+
| STAGE 1: Single-Booster Feasibility Pre-Check                   | STAGE 2: Full Federated Sweep   |
+-----------------------------------------------------------------+---------------------------------+
| - Target: Client 0 Booster (IID), Seed 42                       | - Evaluates all 3 clients       |
| - Evaluate nominal eps = 50.0 (sigma* = 40.85) vs Tier 2        |   (IID and Non-IID ensembles)   |
| - Validate:                                                     | - 5 seeds [42, 43, 44, 45, 46]  |
|   1. Booster loading and tree topology invariance               |   using Common Random Numbers   |
|   2. Leaf clamping to [-2.0, +2.0]                              | - Nominal eps in {1, 5, 10, 50} |
|   3. Inference execution and valid probability range [0, 1]     | - Full sample-weighted ensemble |
|   4. Output SNR, logit shifts, and empirical F1-score           | - Paired statistical tests      |
| -> STOP & REPORT GATE: Report empirical findings before Stage 2 | - Comprehensive JSON & plots    |
+-----------------------------------------------------------------+---------------------------------+
```

### Stage 1: Single-Booster Feasibility Pre-Check
1. Load `models/federated/iid/client_0.joblib`.
2. Extract and clamp leaf values ($C_{\text{leaf}} = 2.0$).
3. Compute $\sigma^* = 40.85$ for nominal $\epsilon = 50.0, \delta = 10^{-5}$.
4. Generate perturbed booster with seed 42.
5. Evaluate on test set and measure:
   - Inference execution stability (zero NaN/Inf values, probabilities in $[0.0, 1.0]$).
   - Logit distribution and probability shift.
   - Attack F1, Precision, Recall, and ROC-AUC.
6. **Stop & Report Gate:** Document Stage 1 empirical results. Report whether the booster functions as a detector or degenerates to trivial majority prediction under this conservative bound.

### Stage 2: Full Federated Multi-Seed Sweep
*(Executed only after Stage 1 passes technical validation and results are reviewed)*
1. Evaluate all 3 clients across IID and Non-IID partitions.
2. Evaluate 5 seeds (`[42, 43, 44, 45, 46]`) using CRN paired design across nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and $\epsilon = \infty$.
3. Compute sample-weighted soft voting ensemble: $P_{\text{global}} = \sum_{k=0}^2 w_k P_k$.
4. Calculate Mean, Standard Deviation, 95% Confidence Intervals, and paired differences ($\Delta_{\text{F1}}$).
5. Generate non-destructive output artifacts.

---

## 7. Artifact Storage & Integrity Guarantees

- **Strictly Preserved Artifacts (Never Modified or Overwritten):**
  - Centralized Baseline: `models/baseline/lightgbm_baseline.joblib`
  - Federated IID Models: `models/federated/iid/client_{0,1,2}.joblib`
  - Federated Non-IID Models: `models/federated/non_iid/client_{0,1,2}.joblib`
  - Processed Datasets: `dataset/processed/train.csv`, `test.csv`
  - Evaluation Records: `results/metrics/federated_evaluation.json`
- **Phase 5 Output Artifacts:**
  - Privatized Boosters: `models/privacy/iid/` and `models/privacy/non_iid/`
  - Metrics File: `results/metrics/privacy_utility_tradeoff.json`
  - Visualization: `results/figures/privacy_utility_tradeoff.png`

---

## 8. Stop Condition & Approval

**STRICT CONSTRAINT:** In accordance with user instructions, no implementation code will be written or executed until this implementation plan (v5), the mathematical review (v4), and the test strategy (v4) have been reviewed and approved.
