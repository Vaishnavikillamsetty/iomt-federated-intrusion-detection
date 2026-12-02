# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v3)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v3)  
**Date:** November 30, 2026  
**Status:** Updated Mathematical Derivations & Empirical Noise Analysis — Awaiting Approval  

---

## 1. Protected Entity & Adjacency Model

### 1.1 Record-Level Adjacency Definition
In this study, privacy is defined strictly at the **network-flow record level**:
- **Replace-One Record Adjacency ($D \sim_{\text{rec}} D'$):**
  Datasets $D$ and $D'$ have identical sample size $|D| = |D'| = N$ and differ in exactly one flow record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$
  where each record $z_i = (x_i, y_i) \in \mathcal{X} \times \{0, 1\}$ represents a single flow vector of 31 features (23 network flow metrics + 8 biometric vitals) and its intrusion label.

### 1.2 Explicit Distinction: Record-Level vs. Patient-Level Privacy
> [!IMPORTANT]
> **Mandatory Scope Limitation:**
> - **What IS evaluated:** Empirical perturbation calibrated to single **network-flow record** sensitivity.
> - **What is NOT evaluated:** Privacy of an entire **human patient** across all historical records.
>
> In IoMT monitoring testbeds (such as WUSTL-EHMS-2020), a single patient sensor continuously transmits telemetry, generating thousands of correlated flow records over time ($K_{\text{patient}} \gg 1$).
> If an adversary observes multiple packets from the same patient, record-level Differential Privacy does not prevent reconstruction of longitudinal patient trajectories because group privacy bounds degrade by a factor of $e^{K_{\text{patient}} \cdot \epsilon}$.
> Establishing true **Patient-Level DP** would require group adjacency ($D \sim_{\text{pat}} D'$ where all records of one patient are replaced), which multiplies sensitivity by the burst size $K_{\text{patient}}$, requiring massive noise that destroys utility for small datasets.
> **We explicitly state that this research investigates record-level privacy only.**

---

## 2. Re-Derivation of Sensitivity for LightGBM Ensembles

### 2.1 Why Unconstrained LightGBM Has Unbounded Global Sensitivity
In standard LightGBM training, gradient-boosted decision trees are grown greedily:
1. **Histogram Gradient Binning:** Loss gradients $g_i$ and hessians $h_i$ are accumulated into discrete bins.
2. **Split Selection:** The algorithm selects the split point $(j^*, \theta^*)$ maximizing gain $\Delta \mathcal{L}$.
3. **Cascading Divergence:** Changing a single record $z_k$ can alter the gradient sum in a bin, flipping an internal split threshold $\theta^*$ at an internal node. This alters the routing path of multiple other records. In subsequent boosting iterations $t=2, \dots, T$, pseudo-residuals cascade, fundamentally changing tree topology and leaf assignments.
4. **Conclusion:** For an unconstrained LightGBM booster, **clipping leaf values alone DOES NOT bound the $L_2$ global sensitivity of the complete model or even of a single tree**. Global sensitivity is mathematically unbounded unless tree structures are fixed or split selection is privatized via noisy exponential mechanisms.

---

### 2.2 Derivation of the Conservative Sensitivity Bound under Fixed Topology

To establish a mathematically defensible sensitivity bound, we formulate the **Conservative Fixed-Topology Leaf-Vector Bound**:

#### Assumptions Required for the Bound:
- **Assumption 1 (Fixed, Public Tree Topology):**
  The tree structure $\mathcal{T}$ (all internal split features, node branching rules, and numerical split thresholds $\theta$) is treated as fixed and public (conditioned on $\mathcal{T}$).
- **Assumption 2 (Uniform Leaf Clamping):**
  Every terminal leaf parameter $v_l$ across all trees is strictly clamped to a symmetric interval $[-C_{\text{leaf}}, +C_{\text{leaf}}]$:
  $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
- **Assumption 3 (Worst-Case Parameter Shift):**
  For neighboring datasets $D \sim_{\text{rec}} D'$, the maximum possible coordinate-wise deviation of any single leaf parameter is bounded by the clipping diameter:
  $$|\tilde{v}_l(D) - \tilde{v}_l(D')| \le C_{\text{leaf}} - (-C_{\text{leaf}}) = 2 \cdot C_{\text{leaf}}$$

#### Mathematical Derivation:
Let $\mathbf{v}(D) \in \mathbb{R}^{L_{\text{total}}}$ be the concatenated vector of all terminal leaf values in a client's booster, where $L_{\text{total}} = \sum_{t=1}^T L_t$ is the total count of leaves across all $T$ trees.

The $L_2$ global sensitivity of the vector query $\mathbf{v}: \mathcal{D} \to \mathbb{R}^{L_{\text{total}}}$ is:
$$\Delta_2(\mathbf{v}) = \sup_{D \sim_{\text{rec}} D'} \|\mathbf{v}(D) - \mathbf{v}(D')\|_2 = \sup_{D \sim_{\text{rec}} D'} \sqrt{\sum_{l=1}^{L_{\text{total}}} |\tilde{v}_l(D) - \tilde{v}_l(D')|^2}$$

Substituting the worst-case coordinate bound $|\tilde{v}_l(D) - \tilde{v}_l(D')| \le 2 C_{\text{leaf}}$:
$$\Delta_2(\mathbf{v}) \le \sqrt{\sum_{l=1}^{L_{\text{total}}} (2 C_{\text{leaf}})^2} = \sqrt{L_{\text{total}} \cdot 4 C_{\text{leaf}}^2} = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$$

$$\boxed{\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}}$$

#### Explicit Scope & Limitations:
1. **Conservative Upper Bound:** This bound is mathematically sound because no leaf coordinate can physically deviate by more than $2 C_{\text{leaf}}$ under any dataset change once clamped.
2. **Conditional Validity Only:** This bound holds **strictly conditioned on fixed tree topology $\mathcal{T}$**.
3. **No Model-Level Guarantee:** Because the original tree topology $\mathcal{T}$ and split thresholds were derived from private training data, this sensitivity bound **DOES NOT protect split thresholds or feature selection**. It protects only the continuous leaf predictions given that structure.

---

## 3. Actual Empirical Leaf Distributions & Magnitude of Noise

We inspected the actual trained LightGBM client boosters from Phase 4 to evaluate empirical leaf statistics:

| Client Booster | Number of Trees ($T$) | Leaves per Tree ($L$) | Total Leaves ($L_{\text{total}}$) | Empirical Leaf Min | Empirical Leaf Max | Empirical Leaf Mean | Empirical Leaf Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Client 0 Booster** | 150 | 31 | **4,650** | -0.237 | +0.175 | -0.009 | **0.050** |
| **Client 1 Booster** | 150 | 31 | **4,650** | -0.394 | +0.160 | -0.009 | **0.052** |
| **Client 2 Booster** | 150 | 31 | **4,650** | -0.107 | +0.185 | -0.009 | **0.051** |

### 3.1 Sensitivity Calculation on Actual Booster:
With $L_{\text{total}} = 4,650$ and clipping threshold $C_{\text{leaf}} = 2.0$:
$$\Delta_2 = 2 \times 2.0 \times \sqrt{4,650} = 4.0 \times 68.19 = \mathbf{272.76}$$

Even if $C_{\text{leaf}}$ were tightened to the empirical maximum ($C_{\text{leaf}} = 0.4$):
$$\Delta_2 = 2 \times 0.4 \times \sqrt{4,650} = 0.8 \times 68.19 = \mathbf{54.55}$$

---

### 3.2 Exact Analytical Gaussian Noise Magnitude ($\Delta_2 = 272.76$, $\delta = 10^{-5}$)
Using the **Analytical Gaussian Mechanism** (Balle & Wang, ICML 2018), we solve the exact error function equation:
$$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$

The resulting required noise scales $\sigma^*$ are:

| Nominal Epsilon ($\epsilon$) | Exact Calibrated Noise ($\sigma^*$) | Empirical Leaf Std | Noise-to-Signal Ratio ($\sigma^* / \text{Std}_{\text{leaf}}$) |
| :---: | :---: | :---: | :---: |
| **$\epsilon = 1.0$** | **$1,017.57$** | $0.050$ | **$20,351 \times$** |
| **$\epsilon = 5.0$** | **$243.27$** | $0.050$ | **$4,865 \times$** |
| **$\epsilon = 10.0$** | **$136.35$** | $0.050$ | **$2,727 \times$** |
| **$\epsilon = 50.0$** | **$40.85$** | $0.050$ | **$817 \times$** |

> [!CAUTION]
> **Fundamental Signal-to-Noise Ratio (SNR) Catastrophe:**
> The true signal in each leaf has a magnitude of only $\approx 0.05$.
> Because the leaf vector dimension is $4,650$, the $L_2$ sensitivity is $\approx 272.76$.
> Calibrating Gaussian noise to this joint sensitivity yields standard deviations ($\sigma \ge 40.85$) that are **hundreds to thousands of times larger than the signal itself**.
> When Gaussian noise of this magnitude is added to leaves, the sum of 150 trees will be dominated by random noise, pushing sigmoid inputs to extreme positive or negative numbers.
> **We predict that under this conservative bound, detection utility will be severely disrupted.**
> In accordance with scientific integrity, we do NOT change the mathematical bound to force higher accuracy; we run the experiment honestly and report the true empirical degradation.

---

## 4. Multi-Client Parallel Composition: Formal Assumptions

Parallel composition in Federated Learning asserts that if mechanisms operate on disjoint datasets, privacy budgets do not sum across clients.

### Required Assumptions for Parallel Composition:
1. **Disjoint Client Datasets:** $D_i \cap D_j = \emptyset$ for all $i \neq j$.
2. **Fixed Data-Independent Partition Assignment:**
   The mapping that assigns record $i$ to client $k$ must be a fixed function of the record index (e.g. pre-assigned sensor ID or static hash), NOT a function of the record's private values (such as feature values or target labels).
3. **Partition Invariance under Replace-One Adjacency:**
   Replacing record $z_i \in D_k$ with $z_i' \in D_k$ must NOT alter the partition assignment of any other record $z_j$.

### Audit of Our Partitioner Implementations:
- **IID Partitioner (`partition_iid`):**
  Shuffles fixed indices with seed 42 and splits into 3 static slices. Client membership is determined strictly by row index, independent of feature values or labels. **Parallel composition holds rigorously for the IID partition.**
- **Non-IID Partitioner (`partition_non_iid`):**
  Groups indices by `Attack_Category` before slicing. If a record is replaced by one with a different class label, the class-subset cardinalities change, potentially shifting other records across splits.
  **Conclusion:** Parallel composition strictly holds for fixed-index partitioning (IID). For label-dependent Non-IID partitioning, partition-assignment sensitivity exists and must be acknowledged as a technical limitation.

---

## 5. Summary of Corrected Terminology

1. **Title:** "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis".
2. **Epsilon Status:** $\epsilon$ is a **nominal noise-calibration parameter** for the leaf vector under fixed public topology, NOT an unconditional model-level DP guarantee.
3. **No Unwarranted Generalization:** We make no claim that this establishes patient-level privacy or full GBDT differential privacy.
