# Phase 5 Implementation Plan (v2): Privacy-Preserving Federated IoMT Intrusion Detection

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v2)  
**Date:** November 30, 2026  
**Status:** Awaiting User Review and Authorization  

---

## 1. Comparative Evaluation of Implementation Options

Before implementing Phase 5, we compare the two candidate paths for privacy preservation in tree-based IoMT models:

| Dimension | Option A: Formal Model-Level DP Tree Learning (DP-GBDT) | Option B: Empirical Leaf-Value Clipping & Gaussian Perturbation |
| :--- | :--- | :--- |
| **Architectural Scope** | Custom DP tree builder implementing private split selection (Exponential Mechanism) and private leaf estimation (Gaussian Mechanism). | Post-processing perturbation of LightGBM booster leaf strings with sensitivity clamping and calibrated Gaussian noise. |
| **Mathematical Guarantee** | **Formally Valid $(\epsilon, \delta)$-Differential Privacy** for the complete model artifact (splits, thresholds, and leaves). | **Conditional Leaf-Output Privacy.** Protects leaf scores given fixed tree topology; does NOT protect split features or thresholds. |
| **Information Protected** | Complete model: splits, thresholds, topology, and leaves. | Terminal leaf output parameters only. |
| **Information Exposed** | Only DP release $(\epsilon, \delta)$ and public feature names. | Split features (e.g. `Heart_rate`), exact thresholds (e.g. $> 115.5$), tree depth, and sample routing paths. |
| **Computational Complexity** | **High:** Requires evaluating exponential mechanism candidate thresholds across all features for every node of every tree. High RAM/CPU overhead. | **Low:** Utilizes LightGBM's highly optimized C++ engine for fast local training, then applies vector perturbation to serialized leaf outputs. |
| **Detection Utility (Expected)** | **Severe Degradation:** In continuous tabular telemetry, noisy split selection causes severe threshold misalignment. Literature shows F1 typically drops to **55%–68%**. | **High Operational Utility:** Preserves optimal split boundaries; leaf perturbation slightly softens probability extremes. Expected F1: **75%–82%** for $\epsilon \ge 5.0$. |
| **Software Feasibility** | Requires custom Cython/C++ tree builder or integrating specialized research libraries (e.g. `diffprivlib` / `dp-gbdt`) which may conflict with LightGBM/Flower. | Fully compatible with existing LightGBM and Flower pipeline; 100% runnable in current virtual environment. |

### Recommendation for Final-Year B.Tech Defense:
We recommend **Option B**, explicitly accompanied by rigorous scientific transparency:
- The project documentation and thesis will clearly classify Option B as an **"Empirical Leaf-Output Perturbation Mechanism with Bounded Sensitivity"**, rather than claiming full model-level DP.
- This provides an authentic experimental study of the privacy-utility trade-off while retaining the core LightGBM intrusion detection performance required for a successful viva demonstration.
- If you prefer Option A, we can construct a specialized standalone DP tree module, accepting the severe drop in detection metrics.

---

## 2. Proposed Module Architecture (Option B)

```text
privacy/
├── __init__.py
├── clipping.py              # Leaf-value clamping to [-C, +C] and sensitivity bounding
├── differential_privacy.py  # Analytical Gaussian noise generator calibrated to bounded sensitivity
├── privacy_budget.py        # RDP and Analytical Gaussian privacy accountant tracking (epsilon, delta)
└── privacy_evaluator.py     # Evaluation harness running repeated-seed privacy-utility sweeps
```

---

## 3. Mathematical Algorithms & Formulations

### A. Leaf Clamping & Sensitivity (`privacy/clipping.py`)
1. For each client booster, parse serialized tree text and identify all `leaf_value` entries.
2. Clamp each leaf value to a symmetric threshold $C_{\text{leaf}}$:
   $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l))$$
3. Under Replace-One Adjacency and fixed tree topology $\mathcal{T}$, changing one record changes at most one leaf per tree.
4. **Ensemble Sensitivity:** For $T$ trees per client with leaf clamp $C_{\text{leaf}}$ and LightGBM $L_2$ regularization $\lambda$:
   $$\Delta_2 = \sqrt{T} \cdot \left( \frac{2 \cdot C_{\text{leaf}}}{\lambda + 1} \right)$$

### B. Analytical Gaussian Perturbation (`privacy/differential_privacy.py`)
1. For user-specified target $\epsilon > 0$ and fixed $\delta = 10^{-5}$ ($< \frac{1}{N_{\text{train}}}$):
2. Solve the Analytical Gaussian Mechanism equation (Balle & Wang, 2018) to find the exact minimal standard deviation $\sigma^*(\Delta_2, \epsilon, \delta)$:
   $$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$
3. For each leaf in the client booster:
   $$v_{\text{private}} = \tilde{v} + \mathcal{N}(0, (\sigma^*)^2)$$
4. Reconstruct the perturbed LightGBM booster string and load it into a valid `lgb.Booster`.

### C. Privacy Accountant (`privacy/privacy_budget.py`)
1. **Parallel Composition across Disjoint Clients:**
   Because client training datasets are disjoint ($D_0 \cap D_1 \cap D_2 = \emptyset$), the global privacy consumption is:
   $$\epsilon_{\text{global}} = \max(\epsilon_0, \epsilon_1, \epsilon_2) = \epsilon_{\text{target}}$$
2. **Accountant Verification:**
   Computes both Analytical Gaussian $(\epsilon, \delta)$ and Rényi DP $(\alpha, \epsilon_{\text{RDP}})$ values to provide dual formal accounting verification.

---

## 4. Privacy-Utility Experimental Design

### Budget Regimes Evaluated:
We evaluate the global federated ensemble across **5 privacy budget regimes**:
1. $\epsilon = 1.0$ (High Privacy, Large Noise)
2. $\epsilon = 5.0$ (Moderate Privacy, Operational Healthcare Baseline)
3. $\epsilon = 10.0$ (Relaxed Privacy, Moderate Noise)
4. $\epsilon = 50.0$ (Very Relaxed Privacy, Minimal Noise)
5. $\epsilon = \infty$ (Zero Noise Baseline: Clipped vs. Unclipped Identity Check)

### Multi-Seed Statistical Evaluation:
To prevent stochastic noise fluctuations from creating false non-monotonicity claims:
- Each privacy regime will be evaluated across **5 independent random noise seeds** (`seeds = [42, 43, 44, 45, 46]`).
- The evaluation will report:
  - Mean $\pm$ Standard Deviation for Accuracy, Precision, Recall, Attack F1, and ROC-AUC.
  - Box plot distribution of F1-scores across privacy budgets.

---

## 5. Required Dependencies

All required dependencies are confirmed installed in the active virtual environment:
- `numpy == 1.26.4`
- `scipy == 1.15.3` (for `scipy.optimize.brentq` and `scipy.stats.norm` in Analytical Gaussian calculation)
- `lightgbm == 4.7.0`
- `scikit-learn == 1.7.2`
- `matplotlib == 3.10.9` & `seaborn == 0.13.2`

No new pip installations are required.

---

## 6. Stop Condition & Approval

**No code will be written until this revised plan (v2) and the accompanying mathematical review and test strategy are reviewed and approved.**
