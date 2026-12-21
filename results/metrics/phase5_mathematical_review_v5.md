# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v5)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v5)  
**Date:** November 30, 2026  
**Status:** Fixed-Topology Conditionality Clarified, Patient-Level Group Privacy Corrected, Utility Collapse Re-scoped — Awaiting Final Approval  

---

## Revision History

| Version | Date | Key Changes |
| :---: | :--- | :--- |
| v2 | Nov 2026 | Initial conservative sensitivity derivation; empirical leaf statistics. |
| v3 | Nov 2026 | Explicit scope limitation; SNR catastrophe; parallel composition audit. |
| v4 | Nov 2026 | Scaler coupling proof; CRN paired design; parallel composition withdrawn. |
| **v5** | **Nov 2026** | **Fixed-topology conditionality tightened; group privacy $\delta$ role corrected; patient-level utility collapse re-framed as expected challenge, not proven result.** |

---

## 1. Protected Entity & Adjacency Model

### 1.1 Record-Level Adjacency Definition
In this study, perturbation sensitivity is formulated strictly at the **network-flow record level**:
- **Replace-One Record Adjacency ($D \sim_{\text{rec}} D'$):**
  Datasets $D$ and $D'$ have identical cardinality $|D| = |D'| = N$ and differ in at most one flow record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$
  where each record $z_i = (x_i, y_i) \in \mathcal{X} \times \{0, 1\}$ consists of 31 input features (23 network flow metrics + 8 biometric patient vitals) and its corresponding binary intrusion label.

### 1.2 Scope Limitation: Record-Level vs. Patient-Level Privacy

> [!IMPORTANT]
> **Mandatory Scope Limitation:**
> - **Evaluated Entity:** Empirical perturbation calibrated to single **network-flow record** sensitivity.
> - **Non-Evaluated Entity:** Privacy of an entire **human patient** across longitudinal multi-packet telemetry.

In IoMT healthcare sensor streams (such as the WUSTL-EHMS-2020 dataset), a physiological monitor continuously transmits biometric telemetry, producing dozens to thousands of correlated packet records per patient ($K_{\text{patient}} \gg 1$).

**Standard Differential Privacy (DP) group privacy theorem:** If a mechanism $\mathcal{M}$ satisfies $(\epsilon, \delta)$-DP under record-level adjacency, then for a group of $K_{\text{patient}}$ records all belonging to one patient, $\mathcal{M}$ satisfies $(K_{\text{patient}} \cdot \epsilon,\; K_{\text{patient}} \cdot e^{(K_{\text{patient}}-1)\epsilon} \cdot \delta)$-DP under patient-level adjacency (i.e. where all $K_{\text{patient}}$ records of that patient are simultaneously replaced). Both $\epsilon$ and $\delta$ degrade with group size.

**Practical consequence:** For even moderate $K_{\text{patient}} = 50$ flows at a nominal $\epsilon = 10$, the patient-level $\epsilon$ would exceed $500$, which provides no meaningful privacy bound in practice. Establishing true **Patient-Level DP** would require formulating the adjacency relation as the removal or replacement of all records of a given patient simultaneously ($D \sim_{\text{pat}} D'$), which scales the sensitivity of the mechanism by $K_{\text{patient}}$ and therefore requires correspondingly more noise.

**Anticipated challenge:** Adding noise calibrated to patient-level sensitivity on the small-to-medium WUSTL-EHMS-2020 dataset ($N = 13{,}054$, 31 features, up to 150 trees) would likely result in substantial utility degradation. This is an **expected and well-understood challenge** in the DP-for-healthcare literature, **not a proven result** for our specific configuration. We state it as a motivation for why we restrict our investigation to record-level sensitivity.

**We explicitly state that this research investigates record-level sensitivity only.**

---

## 2. Derivation of Conservative Sensitivity for LightGBM Ensembles

### 2.1 Why Unconstrained LightGBM Has Unbounded Global Sensitivity
In standard gradient-boosted decision tree (GBDT) training, decision trees are grown greedily:
1. **Histogram Gradient Binning:** Gradients $g_i$ and hessians $h_i$ are accumulated into discrete histogram bins.
2. **Split Gain Maximization:** The learner selects the feature $j^*$ and numerical threshold $\theta^*$ maximizing gain $\Delta \mathcal{L}$.
3. **Cascading Structural Divergence:** Replacing a single record $z_k$ alters histogram bin sums, potentially shifting a split threshold $\theta^*$ or flipping the chosen split feature $j^*$ at an internal node. This alters the routing of other training records into subtrees.
4. **Inter-Tree Cascade:** In subsequent boosting rounds $t \in \{2, \dots, T\}$, residuals cascade across trees.
5. **Conclusion:** For an unconstrained LightGBM booster, **clipping leaf values alone DOES NOT bound the $L_2$ global sensitivity of the complete model or even of a single tree**. Global sensitivity is mathematically unbounded unless tree structures are fixed before leaf fitting or split selection is privatized via randomized mechanisms.

---

### 2.2 Conservative Fixed-Topology Leaf-Vector Bound

#### Precise Scope Statement

> [!IMPORTANT]
> The bound derived below is **strictly conditional on two simultaneous requirements**:
> 1. **Identical, fixed tree topology $\mathcal{T}$:** The number of trees $T$, the number of leaves per tree $L_t$, all internal split features, all split thresholds, and all tree branching decisions are assumed to be **the same fixed constants** for both datasets $D$ and $D'$.
> 2. **Fixed vector dimension:** The total leaf count $L_{\text{total}} = \sum_{t=1}^{T} L_t$ must be **the same** for both $D$ and $D'$.
>
> **This bound DOES NOT establish sensitivity or Differential Privacy for the actual data-dependent LightGBM model**, because:
> - The actual topology $\mathcal{T}$ was **learned from private training data** and therefore varies across neighboring datasets.
> - The actual $L_{\text{total}}$ may vary between neighboring datasets if any tree has fewer leaves due to different early-stopping or pruning triggered by the training data change.
> - Even the choice of features used at internal split nodes was influenced by the private data.
>
> The bound is presented as a **conditional upper bound on the leaf-output vector, given that topology is treated as a fixed, public quantity**. It does not close the information leakage through split features, split thresholds, tree depth, or branching structure.

#### Assumptions Required for the Bound:
- **Assumption 1 (Fixed, Public Tree Topology):**
  The tree structure $\mathcal{T}$ (all internal split features, node branching rules, numerical split thresholds $\theta$, and total leaf count $L_{\text{total}}$) is treated as fixed and public, i.e. conditioned on $\mathcal{T}$.
- **Assumption 2 (Uniform Leaf Clamping):**
  Every terminal leaf parameter $v_l$ across all trees is strictly clamped to a symmetric interval $[-C_{\text{leaf}}, +C_{\text{leaf}}]$:
  $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
- **Assumption 3 (Worst-Case Parameter Shift):**
  For neighboring datasets $D \sim_{\text{rec}} D'$ with identical fixed topology, the maximum coordinate-wise leaf deviation is bounded by the clipping diameter:
  $$|\tilde{v}_l(D) - \tilde{v}_l(D')| \le 2 \cdot C_{\text{leaf}}$$

#### Mathematical Derivation:
Let $\mathbf{v}(D) \in \mathbb{R}^{L_{\text{total}}}$ be the concatenated clipped leaf vector. The $L_2$ sensitivity is:
$$\Delta_2(\mathbf{v}) = \sup_{D \sim_{\text{rec}} D'} \|\mathbf{v}(D) - \mathbf{v}(D')\|_2 \le \sqrt{\sum_{l=1}^{L_{\text{total}}} (2 C_{\text{leaf}})^2} = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$$

$$\boxed{\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}} \quad \text{(conditional on fixed topology and fixed } L_{\text{total}}\text{)}}$$

---

## 3. Empirical Leaf Distributions & Noise Magnitudes

The Phase 4 client boosters were inspected. Leaf counts are recorded as empirically observed values from the trained models and are used as the basis for all sensitivity calculations. During implementation, leaf counts **must be computed dynamically** from each booster artifact rather than assumed.

| Client Booster | Trees ($T$) | Leaves per Tree | $L_{\text{total}}$ (Observed) | Leaf Min | Leaf Max | Leaf Mean | Leaf Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Client 0 (IID)** | 150 | 31 | **4,650** | -0.237 | +0.175 | -0.009 | **0.050** |
| **Client 1 (IID)** | 150 | 31 | **4,650** | -0.394 | +0.160 | -0.009 | **0.052** |
| **Client 2 (IID)** | 150 | 31 | **4,650** | -0.107 | +0.185 | -0.009 | **0.051** |

> [!NOTE]
> The observed leaf counts (all 4,650) are consistent across all three IID clients because all boosters were trained with identical hyperparameters (`num_leaves=31`, `n_estimators=150`) and all converged without early stopping on their respective partitions. **Non-IID client boosters must be validated separately** at implementation time, as their different class distributions could in principle produce different convergence behaviour.

### 3.1 Sensitivity Calculation (Based on Observed $L_{\text{total}}$):
With $L_{\text{total}} = 4{,}650$ (observed) and clipping threshold $C_{\text{leaf}} = 2.0$:
$$\Delta_2 = 2 \times 2.0 \times \sqrt{4{,}650} = 4.0 \times 68.19 = \mathbf{272.76}$$

For reference, with $C_{\text{leaf}}$ tightened to the empirical range maximum ($C_{\text{leaf}} = 0.4$):
$$\Delta_2 = 2 \times 0.4 \times \sqrt{4{,}650} = 0.8 \times 68.19 = \mathbf{54.55}$$

---

### 3.2 Exact Analytical Gaussian Noise Magnitude ($\Delta_2 = 272.76$, $\delta = 10^{-5}$)
Using the **Analytical Gaussian Mechanism** (Balle & Wang, ICML 2018):
$$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$

| Nominal $\epsilon$ | Exact $\sigma^*$ | Empirical Leaf Std | $\sigma^* / \text{Std}_{\text{leaf}}$ |
| :---: | :---: | :---: | :---: |
| $1.0$ | $1{,}017.57$ | $0.050$ | $20{,}351\times$ |
| $5.0$ | $243.27$ | $0.050$ | $4{,}865\times$ |
| $10.0$ | $136.35$ | $0.050$ | $2{,}727\times$ |
| $50.0$ | $40.85$ | $0.050$ | $817\times$ |

> [!CAUTION]
> **Fundamental Signal-to-Noise Ratio Problem:**
> The true signal in each leaf has standard deviation $\approx 0.05$.
> The conservative $L_2$ sensitivity ($\approx 272.76$) requires Gaussian noise with $\sigma^* \ge 40.85$, which is hundreds to thousands of times larger than the signal.
> When such noise is added, the cumulative sum of 150 trees will be dominated by random noise, pushing logit inputs far from zero.
> **We expect this to severely disrupt detection utility under the conservative bound.** This expectation is stated in advance as a prediction, not a proven result. The experiment will be executed and reported honestly regardless of outcome.

---

## 4. Scaler Coupling Audit & Invalidation of Parallel Composition

### 4.1 Inspection of Preprocessing Pipeline
Audited `data_processing/preprocess.py` lines 101–103:
```python
self.scaler = StandardScaler()
X_train_scaled = self.scaler.fit_transform(X_train)
```
The `StandardScaler` is fitted centrally on the entire training set ($N = 13{,}054$), computing global means $\mu_j$ and standard deviations $\sigma_j$ across all 31 features. The clients load `dataset/processed/train.csv`, which already contains these centrally scaled values.

### 4.2 Coupling Mechanism
For record $i$, feature $j$:
$$\tilde{x}_{i,j} = \frac{x_{i,j} - \mu_j(D)}{\sigma_j(D)}$$
Replacing record $z_a \in D_1$ changes $\mu_j(D)$ and $\sigma_j(D)$, thereby shifting the normalized input of every record in $D_2, D_3$. This violates the independence premise of McSherry's Parallel Composition Theorem.

### 4.3 Formal Withdrawal of Global Epsilon Accounting
We formally withdraw the claim $\epsilon_{\text{global}} = \max_k \epsilon_k$. In Phase 5, $\epsilon$ is tracked **strictly as a local conditional noise-calibration parameter for each client's individual leaf vector**. No system-wide global DP guarantee is claimed.

### 4.4 Conditions Required for Legitimate Parallel Composition
1. Each client $k$ fits its own `StandardScaler` exclusively on its local partition $D_k$.
2. Features are scaled using data-independent domain bounds.
3. Global statistics are released via a differentially private mechanism before local training.

---

## 5. Multi-Seed Statistical Design: Common Random Numbers (CRN)

### 5.1 Purpose of CRN — Experimental Pairing Only

> [!IMPORTANT]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.**
> Using a shared base vector $\mathbf{Z}_s$ across different $\epsilon$ levels for the same seed $s$ is a **simulation design choice** that reduces the variance attributable to random noise direction, making it easier to detect the effect of noise magnitude on utility.
> CRN does **not** provide any additional privacy protection, does not alter $(\epsilon, \delta)$ parameters, and does not constitute a Differential Privacy guarantee of any kind.

### 5.2 Mathematical Formulation
For each seed $s \in \{42, 43, 44, 45, 46\}$:
1. Sample one fixed base vector at seed $s$: $\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$
2. For each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, construct the scaled perturbation:
   $$\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$$
3. Perturbed leaf vector: $\mathbf{v}_{\epsilon, s} = \tilde{\mathbf{v}} + \sigma^*(\epsilon) \cdot \mathbf{Z}_s$

For every pair $(\epsilon_A, \epsilon_B)$ under seed $s$, the perturbation directions are identical and only their magnitudes differ, enabling paired comparison of utility differences.

### 5.3 $\epsilon = \infty$ as Clipped Zero-Noise Reference
The condition $\epsilon = \infty$ in this study is **explicitly defined as**: apply leaf clamping with $C_{\text{leaf}} = 2.0$ but inject **zero Gaussian noise** ($\sigma^* = 0$). This is Tier 2 in the benchmark protocol and serves as the reference for isolating the effect of Gaussian noise from the effect of leaf clamping.

> [!NOTE]
> $\epsilon = \infty$ does not mean the model has infinite utility or unlimited privacy exposure. It simply denotes the clamped, deterministic booster with no stochastic noise injection, used as an experimental control.

### 5.4 Paired Statistical Testing
Paired differences under CRN:
$$\Delta_{\text{F1}, s}(\epsilon_A, \epsilon_B) = \text{F1}(\epsilon_A, s) - \text{F1}(\epsilon_B, s)$$
Evaluated with:
- **Paired Student's $t$-test** ($H_0: \mathbb{E}[\Delta_{\text{F1}}] = 0$, two-sided, $\alpha = 0.05$)
- **Wilcoxon Signed-Rank Test** (non-parametric, robust to non-normality)

With $M = 5$ seeds, all results are designated **"Preliminary Feasibility Findings"** and interpreted conservatively.

---

## 6. Summary of Formal Scope & Accepted Nomenclature

| Item | Accepted Position |
| :--- | :--- |
| **Study title** | "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis" |
| **Sensitivity bound** | $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$, conditional on identical fixed topology and fixed $L_{\text{total}}$ |
| **Sensitivity scope** | Covers clipped leaf output values only; does NOT cover split features, thresholds, or tree structure |
| **Model-level DP** | Not established; actual topology is data-dependent |
| **Epsilon status** | Nominal noise-calibration parameter; not an unconditional DP guarantee |
| **Epsilon = infinity** | Clipped zero-noise reference (Tier 2); not a privacy claim |
| **CRN** | Experimental pairing technique for variance reduction; not a privacy mechanism |
| **Parallel composition** | Withdrawn due to centralized scaler coupling |
| **Patient-level privacy** | Not evaluated; noted as an expected challenge |
| **Utility degradation** | Expected under conservative bound; will be reported empirically without manipulation |
