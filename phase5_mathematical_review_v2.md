# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v2)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v2)  
**Date:** November 30, 2026  
**Status:** Rigorous Mathematical Basis — Awaiting Final Review Before Implementation  

---

## 1. Protected Individual & Adjacency Model

### 1.1 Record-Level Adjacency Definition
In this study, privacy is defined strictly at the **network-flow record level**:
- **Replace-One Record Adjacency ($D \sim_{\text{rec}} D'$):**
  Datasets $D$ and $D'$ have identical cardinality $|D| = |D'| = N$ and differ in at most one flow record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$
  where each record $z_i = (x_i, y_i) \in \mathcal{X} \times \{0, 1\}$ represents a single flow vector of 31 features (23 flow metrics + 8 biometric vitals) and its intrusion label.

### 1.2 Explicit Distinction: Record-Level vs. Patient-Level Privacy
> [!IMPORTANT]
> **Essential Scope Limitation:**
> - **What IS evaluated:** Privacy of a **single network-flow record** against membership inference.
> - **What is NOT evaluated:** Privacy of an entire **human patient** across all historical records.
>
> In IoMT monitoring testbeds (such as WUSTL-EHMS-2020), a single patient device continuously transmits telemetry, generating hundreds or thousands of flow records over an observation period ($K_{\text{patient}} \gg 1$).
> If an adversary possesses multiple packets from the same patient, record-level Differential Privacy does not prevent reconstruction of longitudinal patient trajectories because group privacy bounds degrade by a factor of $e^{K_{\text{patient}} \cdot \epsilon}$.
> Establishing true **Patient-Level DP** would require group adjacency ($D \sim_{\text{pat}} D'$ where all records of one patient are replaced), which multiplies sensitivity by the maximum burst size $K_{\text{patient}}$, requiring massive noise that destroys utility for small datasets.
> **We explicitly state that this research investigates record-level privacy only.**

---

## 2. Re-Derivation of Sensitivity for LightGBM Ensembles

### 2.1 The Invalidation of the Previous Sensitivity Formula
The previously proposed formula:
$$\Delta_2 = \sqrt{T} \cdot \left( \frac{2 \cdot C_{\text{leaf}}}{\lambda + 1} \right) \quad \text{[REJECTED / INVALID]}$$
is **hereby formally withdrawn**.

**Why the Previous Formula Fails in Gradient Boosting:**
1. **Partition Assumption Violation Across Trees:**
   While records partition disjointly across the leaves of a *single* tree, in gradient boosting, tree $t$ fits the pseudo-residuals of all prior trees:
   $$g_i^{(t)} = p_i^{(t-1)} - y_i, \quad h_i^{(t)} = p_i^{(t-1)}(1 - p_i^{(t-1)})$$
2. **Inter-Tree Cascades:**
   Altering one record $z$ changes $\hat{y}^{(1)}(z)$. In subsequent trees $t = 2, \dots, T$, that change alters the loss gradients of $z$. When other records co-occur with $z$ in downstream leaves, the gradient sums $\sum g_i$ for those leaves change, causing leaf output shifts even for records that did not change!
3. **Unbounded Global Sensitivity in Unconstrained GBDT:**
   Because LightGBM uses greedy, data-dependent split selection, changing one record can alter an internal split threshold, completely redirecting multiple records to different subtrees. Therefore, global sensitivity for an unconstrained LightGBM booster is mathematically unbounded.

---

### 2.2 Derivation of the Conservative Bound under Fixed Topology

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

## 3. Gaussian Release Mechanism: Single Joint Vector Release

To avoid mixing ensemble sensitivity with iterative per-tree composition, we define **one unified release mechanism**:

### 3.1 Single Joint Vector Release Mechanism
- **Vector Definition:**
  Each client trains its local LightGBM model ($T = 150$ trees, maximum leaves per tree $L = 31$, yielding $L_{\text{total}} \le 4,650$ leaves).
  The client extracts the complete vector of leaf parameters:
  $$\mathbf{v} = (v_1, v_2, \dots, v_{L_{\text{total}}}) \in [-C_{\text{leaf}}, +C_{\text{leaf}}]^{L_{\text{total}}}$$
- **Gaussian Mechanism Definition:**
  The client releases the privatized vector $\mathbf{v}_{\text{priv}}$ by adding independent zero-mean Gaussian noise to every coordinate:
  $$\mathbf{v}_{\text{priv}} = \mathbf{v} + \mathbf{\xi}, \quad \text{where } \mathbf{\xi} \sim \mathcal{N}\left(0, \sigma^2 \mathbf{I}_{L_{\text{total}}}\right)$$
- **Noise Calibration:**
  The standard deviation $\sigma$ is calibrated **once** to the joint $L_2$ sensitivity $\Delta_2 = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ using the **Analytical Gaussian Mechanism** (Balle & Wang, 2018).

### 3.2 The Analytical Gaussian Mechanism Formulation
For target nominal privacy parameters $(\epsilon, \delta)$ with $\epsilon > 0$ and $\delta \in (0, 1)$:
The noise scale $\sigma^*$ is the unique positive root of the exact error function equation:
$$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$
where $\Phi(z) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^z e^{-t^2/2} dt$.
- We solve for $\sigma^*$ numerically using Brent's method (`scipy.optimize.brentq`), which is exact and valid for all $\epsilon > 0$ (including $\epsilon \in \{5.0, 10.0, 50.0\}$).

---

## 4. Multi-Client Composition in Federated Learning

### 4.1 Parallel Composition across Clients
In our simulated IoMT architecture, the WUSTL training data is strictly partitioned into disjoint sets across the 3 clients:
$$D_{\text{train}} = D_0 \cup D_1 \cup D_2, \quad \text{with } D_i \cap D_j = \emptyset \quad \forall i \neq j$$
- **Theorem (Parallel Composition of DP):**
  If client $k$ applies mechanism $\mathcal{M}_k$ to private dataset $D_k$, and each $\mathcal{M}_k$ satisfies conditional $(\epsilon, \delta)$-DP on its domain, then the combined release:
  $$\mathcal{M}(D) = (\mathcal{M}_0(D_0), \mathcal{M}_1(D_1), \mathcal{M}_2(D_2))$$
  satisfies **conditional $(\epsilon, \delta)$-DP** with:
  $$\epsilon_{\text{global}} = \max(\epsilon_0, \epsilon_1, \epsilon_2) = \epsilon, \quad \delta_{\text{global}} = \max(\delta_0, \delta_1, \delta_2) = \delta$$
- **Accounting Implication:** The privacy budget does not multiply across the 3 clients.

---

## 5. Explicit Privacy Terminology & Scope Disclaimer

> [!CAUTION]
> **Mandatory Research Disclaimer:**
> 1. The experiment MUST be described in all reports and artifacts as:  
>    **"Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"**.
> 2. We explicitly DO NOT claim formal model-level Differential Privacy.
> 3. The reported parameter $\epsilon$ represents a **nominal privacy budget parameter calibrated to leaf-vector sensitivity under the assumption of fixed, public tree topology**.
> 4. An adversary inspecting the released booster string can view all split features and split thresholds without noise.
