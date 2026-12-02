# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v6)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v6)  
**Date:** November 30, 2026  
**Status:** Patient-Level Group Privacy Re-scoped as Hypothetical; All Prior Corrections Preserved — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v2 | Initial conservative sensitivity derivation; empirical leaf statistics. |
| v3 | Explicit scope limitation; SNR catastrophe; parallel composition audit. |
| v4 | Scaler coupling proof; CRN paired design; parallel composition withdrawn. |
| v5 | Fixed-topology conditionality tightened; group privacy $\delta$ role corrected; patient-level utility collapse re-framed as expected challenge. |
| **v6** | **Patient-level group privacy calculation re-scoped as hypothetical illustration only. Since this experiment does not establish record-level DP, no patient-level DP claim of any kind is made or implied.** |

---

## 1. Protected Entity & Adjacency Model

### 1.1 Record-Level Adjacency Definition
In this study, perturbation sensitivity is formulated strictly at the **network-flow record level**:

- **Replace-One Record Adjacency ($D \sim_{\text{rec}} D'$):**
  Datasets $D$ and $D'$ have identical cardinality $|D| = |D'| = N$ and differ in at most one flow record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$
  where each record $z_i = (x_i, y_i) \in \mathcal{X} \times \{0, 1\}$ consists of 31 input features (23 network flow metrics + 8 biometric patient vitals) and its binary intrusion label.

### 1.2 Scope Limitation: Record-Level vs. Patient-Level Privacy

> [!IMPORTANT]
> **Mandatory Scope Limitation:**
> - **Evaluated entity:** Empirical perturbation calibrated to single **network-flow record** sensitivity.
> - **Non-evaluated entity:** Privacy of an entire **human patient** across longitudinal multi-packet telemetry.

In IoMT healthcare sensor streams (such as the WUSTL-EHMS-2020 dataset), a physiological monitor continuously transmits biometric telemetry, producing dozens to thousands of correlated packet records per patient ($K_{\text{patient}} \gg 1$).

#### Hypothetical Illustration of Group Privacy (Not Applicable to This Experiment)

The standard DP group privacy theorem states: *if* a mechanism $\mathcal{M}$ satisfies $(\epsilon, \delta)$-DP under record-level adjacency, *then* for a group of $K$ records it satisfies $(K\epsilon,\; K e^{(K-1)\epsilon} \cdot \delta)$-DP under group-level adjacency. This shows that both the $\epsilon$ and $\delta$ parameters degrade with group size.

> [!CAUTION]
> **This group-privacy calculation is a hypothetical illustration only.**
>
> The present experiment does **not** establish record-level $(\epsilon, \delta)$-DP for the released LightGBM model. The actual tree topology, split features, and split thresholds are data-dependent and are released without differential privacy noise. Because the prerequisite — a valid record-level DP mechanism — is not satisfied, **no patient-level DP guarantee of any kind is claimed or implied, neither from the group privacy theorem nor from any other argument**.
>
> The illustration is presented solely to motivate why patient-level privacy is out of scope and why a patient-level adjacency analysis would require radically different noise levels, independent of whether record-level DP is established.

Establishing true patient-level DP would require formulating the adjacency as the replacement of all records belonging to one patient ($D \sim_{\text{pat}} D'$) and calibrating noise to that group sensitivity — an approach expected to cause severe utility degradation on the WUSTL-EHMS-2020 dataset ($N = 13{,}054$). This is stated as an **anticipated engineering challenge** in the DP-for-healthcare literature, not as a proven result for our specific configuration.

**We explicitly state that this research investigates record-level sensitivity only, and that no Differential Privacy guarantee of any level is established.**

---

## 2. Derivation of Conservative Sensitivity for LightGBM Ensembles

### 2.1 Why Unconstrained LightGBM Has Unbounded Global Sensitivity
In standard GBDT training:
1. **Histogram Gradient Binning:** Gradients $g_i$ and hessians $h_i$ accumulate into discrete bins.
2. **Split Gain Maximization:** The learner greedily selects feature $j^*$ and threshold $\theta^*$ maximizing gain.
3. **Cascading Structural Divergence:** Replacing one record can flip a split threshold or feature at an internal node, altering the routing of all other records.
4. **Inter-Tree Cascade:** Residuals from modified predictions propagate through all subsequent boosting rounds.
5. **Conclusion:** For an unconstrained LightGBM booster, **leaf-value clipping alone does not bound the $L_2$ global sensitivity of the complete model**. Sensitivity is unbounded unless tree structures are fixed before leaf fitting.

---

### 2.2 Conservative Fixed-Topology Leaf-Vector Bound

#### Precise Scope Statement

> [!IMPORTANT]
> The bound derived below is **strictly conditional on two simultaneous requirements**:
> 1. **Identical, fixed tree topology $\mathcal{T}$:** Number of trees $T$, leaves per tree $L_t$, all split features, all split thresholds, and all branching decisions are identical fixed constants for both $D$ and $D'$.
> 2. **Fixed vector dimension:** $L_{\text{total}} = \sum_{t=1}^{T} L_t$ must be the same for both $D$ and $D'$.
>
> **This bound DOES NOT establish sensitivity or Differential Privacy for the actual data-dependent LightGBM model**, because:
> - The actual topology $\mathcal{T}$ is learned from private training data and varies across neighbouring datasets.
> - The actual $L_{\text{total}}$ may vary (e.g. different early-stopping behaviour).
> - Split features and thresholds are themselves private information.
>
> The bound is presented solely as a **conditional upper bound on the leaf-output vector given that topology is treated as a fixed, public quantity**. It does not close the information leakage through split features, thresholds, tree depth, or branching structure.

#### Required Assumptions:
- **A1 (Fixed Public Topology):** $\mathcal{T}$ is fixed and public, conditioned upon.
- **A2 (Uniform Leaf Clamping):** $\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l))$ for all $l \in \{1, \dots, L_{\text{total}}\}$.
- **A3 (Worst-Case Deviation):** $|\tilde{v}_l(D) - \tilde{v}_l(D')| \le 2 C_{\text{leaf}}$ for any $D \sim_{\text{rec}} D'$ with identical fixed topology.

#### Derivation:
$$\Delta_2(\mathbf{v}) = \sup_{D \sim_{\text{rec}} D'} \|\mathbf{v}(D) - \mathbf{v}(D')\|_2 \le \sqrt{\sum_{l=1}^{L_{\text{total}}} (2C_{\text{leaf}})^2} = 2C_{\text{leaf}}\sqrt{L_{\text{total}}}$$

$$\boxed{\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}} \quad \text{(conditional on fixed topology and fixed } L_{\text{total}}\text{)}}$$

---

## 3. Empirical Leaf Distributions & Noise Magnitudes

Leaf counts are empirically observed from Phase 4 trained models. During implementation, all counts **must be computed dynamically** from each booster artifact via `booster.dump_model()` traversal — never assumed.

| Client Booster | Trees ($T$) | Total Leaves $L_{\text{total}}$ (observed) | Leaf Std |
|:---|:---:|:---:|:---:|
| IID Client 0 | 150 | **4,650** | 0.050 |
| IID Client 1 | 150 | **4,650** | 0.052 |
| IID Client 2 | 150 | **4,650** | 0.051 |
| Non-IID Client 0–2 | TBV | TBV | TBV |

> [!NOTE]
> Non-IID leaf counts must be validated dynamically at implementation time. If any booster has $L_{\text{total}} \neq 4{,}650$, $\Delta_2$ is recomputed from the actual value.

### 3.1 Sensitivity (Using Observed IID $L_{\text{total}}$):
$$\Delta_2 = 2 \times 2.0 \times \sqrt{4{,}650} = 272.76 \quad (C_{\text{leaf}} = 2.0)$$

### 3.2 Exact Analytical Gaussian Noise Magnitude ($\Delta_2 = 272.76$, $\delta = 10^{-5}$):

Using the Analytical Gaussian Mechanism (Balle & Wang, ICML 2018):
$$\Phi\!\left(\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) - e^\epsilon \Phi\!\left(-\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) = \delta$$

| Nominal $\epsilon$ | $\sigma^*$ | Leaf Std | $\sigma^* / \text{Std}$ |
|:---:|:---:|:---:|:---:|
| $1.0$ | $1{,}017.57$ | $0.050$ | $20{,}351\times$ |
| $5.0$ | $243.27$ | $0.050$ | $4{,}865\times$ |
| $10.0$ | $136.35$ | $0.050$ | $2{,}727\times$ |
| $50.0$ | $40.85$ | $0.050$ | $817\times$ |

> [!CAUTION]
> **Noise-to-Signal Catastrophe:** $\sigma^*$ is hundreds to thousands of times larger than the leaf signal std ($\approx 0.05$). We expect severe utility degradation under the conservative bound. This is stated as a prediction; the experiment will be reported honestly regardless of outcome.

---

## 4. Scaler Coupling Audit & Invalidation of Parallel Composition

### 4.1 Central Scaler Coupling
`data_processing/preprocess.py` lines 101–103 fit a `StandardScaler` on the full 13,054-row training pool before partitioning. Replacing one record changes global $\mu_j$ and $\sigma_j$, shifting the normalized inputs of all clients. This violates the independence premise of McSherry's Parallel Composition Theorem.

### 4.2 Formal Withdrawal
We withdraw the claim $\epsilon_{\text{global}} = \max_k \epsilon_k$. $\epsilon$ is tracked strictly as a **local conditional noise-calibration parameter for each client's individual leaf vector**. No system-wide global DP guarantee is claimed.

### 4.3 Conditions for Legitimate Parallel Composition
1. Each client fits its own `StandardScaler` exclusively on its local partition.
2. Features are scaled using data-independent domain bounds.
3. Global statistics are released via a differentially private mechanism before local training.

---

## 5. Multi-Seed Statistical Design: Common Random Numbers (CRN)

### 5.1 CRN Purpose — Experimental Pairing Only

> [!IMPORTANT]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.** It does not alter $(\epsilon, \delta)$ parameters and does not provide any privacy protection. Sharing base vector $\mathbf{Z}_s$ across different $\epsilon$ values for the same seed eliminates directional noise variance, isolating the effect of noise magnitude on utility.

### 5.2 Mathematical Formulation
For each seed $s \in \{42, 43, 44, 45, 46\}$:
1. Sample one fixed base vector: $\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$, where $L_{\text{total}}$ is derived dynamically from the booster.
2. For each nominal $\epsilon$: $\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$
3. Perturbed vector: $\mathbf{v}_{\epsilon, s} = \tilde{\mathbf{v}} + \sigma^*(\epsilon) \cdot \mathbf{Z}_s$

**Noise streams are independent across clients**: Client $k$'s $\mathbf{Z}_s^{(k)}$ is seeded at $s + k \cdot 100$ (or equivalent client-indexed offset) so that perturbation vectors are statistically independent across clients while remaining reproducible. Within a single client, $\mathbf{Z}_s^{(k)}$ is shared across all $\epsilon$ values (CRN).

### 5.3 $\epsilon = \infty$ Definition
$\epsilon = \infty$ is explicitly defined as: apply clamping $C_{\text{leaf}} = 2.0$ with **zero Gaussian noise** ($\sigma^* = 0.0$). This is the Tier 2 clipped zero-noise reference used as the experimental baseline for measuring the pure effect of noise addition. It is not a privacy regime.

### 5.4 Paired Statistical Testing
$$\Delta_{\text{F1}, s}(\epsilon_A, \epsilon_B) = \text{F1}(\epsilon_A, s) - \text{F1}(\epsilon_B, s)$$
Evaluated with:
- **Paired Student's $t$-test** ($H_0: \mathbb{E}[\Delta_{\text{F1}}] = 0$, two-sided, $\alpha = 0.05$)
- **Wilcoxon Signed-Rank Test** (non-parametric)

With $M = 5$ seeds, all results are **"Preliminary Feasibility Findings"**.

---

## 6. Summary of Formal Scope & Accepted Nomenclature

| Item | Accepted Position |
|:---|:---|
| **Study title** | "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis" |
| **Sensitivity bound** | $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$, conditional on identical fixed topology and fixed $L_{\text{total}}$ |
| **Sensitivity scope** | Covers clipped leaf output values only; does NOT cover split features, thresholds, or tree structure |
| **Model-level DP** | Not established; actual topology is data-dependent |
| **Record-level DP** | Not established by this experiment |
| **Patient-level DP** | Not established; group privacy calculation presented as hypothetical illustration only |
| **Epsilon status** | Nominal noise-calibration parameter; not a DP guarantee |
| **Epsilon = infinity** | Clipped zero-noise reference (Tier 2); not a privacy claim |
| **CRN** | Experimental variance-reduction pairing technique; not a privacy mechanism |
| **Noise across clients** | Independent per-client noise streams (client-indexed seeds) |
| **Parallel composition** | Withdrawn due to centralized scaler coupling |
| **Utility degradation** | Expected under conservative bound; will be reported empirically without manipulation |
