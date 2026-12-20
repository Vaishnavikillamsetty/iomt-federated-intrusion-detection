# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v8)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v8)  
**Date:** December 2, 2026  
**Status:** Partition-Specific CRN Stream Policy Formulated, Ensemble-vs-Client Metadata Separation Aligned — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v4 | Scaler coupling proof; CRN paired design; parallel composition withdrawn. |
| v5 | Fixed-topology conditionality tightened; group privacy $\delta$ role corrected; patient-level utility collapse re-framed as expected challenge. |
| v6 | Patient-level group privacy calculation re-scoped as hypothetical illustration only. |
| v7 | Clarified $\epsilon$ as nominal noise-calibration parameter under fixed-topology assumptions; exact 5-pair Wilcoxon $p_{\min} = 0.0625 > 0.05$ documented. |
| **v8** | **Explicitly defined partition-specific CRN streams via `SeedSequence([partition_code, s, k])` and aligned dimension-safe multi-client handling; aligned ensemble vs. per-client accounting and pre-scaled Phase 4 inference assumptions.** |

---

## 1. Protected Entity & Scope Limitation

### 1.1 Record-Level Adjacency Definition (Calibration Context Only)
In the noise-calibration formula, perturbation sensitivity is formulated hypothetically at the **network-flow record level**:

- **Replace-One Record Adjacency ($D \sim_{\text{rec}} D'$):**
  Datasets $D$ and $D'$ have identical cardinality $|D| = |D'| = N$ and differ in at most one flow record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$
  where each record $z_i = (x_i, y_i) \in \mathcal{X} \times \{0, 1\}$ consists of 31 input features (23 network flow metrics + 8 biometric patient vitals) and its binary intrusion label.

> [!CAUTION]
> **Critical Clarification on $\epsilon$ and Record-Level Privacy:**
> In this study, $\epsilon$ is strictly a **nominal noise-calibration parameter computed under an idealized fixed-topology assumption**. It is **not** a valid record-level sensitivity bound and **does not establish a valid record-level, model-level, or patient-level Differential Privacy guarantee** for the actual data-dependent LightGBM models.

### 1.2 Scope Limitation: Record-Level Calibration vs. Patient-Level Privacy

> [!IMPORTANT]
> **Mandatory Scope Limitation:**
> - **Evaluated mechanism:** Empirical leaf-value clipping and Gaussian perturbation calibrated via a nominal parameter $\epsilon$ under fixed-topology assumptions.
> - **Non-evaluated entity:** Privacy of an entire **human patient** across longitudinal multi-packet telemetry, as well as end-to-end record-level or model-level DP for data-dependent trees.

In IoMT healthcare sensor streams (such as the WUSTL-EHMS-2020 dataset), a physiological monitor continuously transmits biometric telemetry, producing dozens to thousands of correlated packet records per patient ($K_{\text{patient}} \gg 1$).

#### Hypothetical Illustration of Group Privacy (Not Applicable to This Experiment)

The standard DP group privacy theorem states: *if* a mechanism $\mathcal{M}$ satisfies $(\epsilon, \delta)$-DP under record-level adjacency, *then* for a group of $K$ records it satisfies $(K\epsilon,\; K e^{(K-1)\epsilon} \cdot \delta)$-DP under group-level adjacency. This illustrates how both $\epsilon$ and $\delta$ degrade with group size.

> [!CAUTION]
> **This group-privacy calculation is a hypothetical illustration only.**
>
> The present experiment does **not** establish record-level $(\epsilon, \delta)$-DP for the released LightGBM model. The actual tree topology, split features, split thresholds, and central preprocessing scaler are data-dependent and are not sanitized with differential privacy noise. Because the prerequisite — a valid record-level DP mechanism — is not satisfied, **no patient-level DP guarantee of any kind is claimed or implied, neither from the group privacy theorem nor from any other argument**.

Establishing true patient-level DP would require formulating adjacency as the simultaneous replacement of all records belonging to one patient ($D \sim_{\text{pat}} D'$) and privatizing both tree construction and leaf values at group sensitivity — an approach expected to pose severe utility challenges on datasets of the scale of WUSTL-EHMS-2020 ($N = 13{,}054$). This is noted solely as an **expected challenge** in the DP-for-healthcare literature, not as a proven empirical result for our configuration.

---

## 2. Derivation of Conditional Sensitivity Under Fixed Public Topology

### 2.1 Why Unconstrained LightGBM Has Unbounded Global Sensitivity
In standard GBDT training:
1. **Histogram Gradient Binning:** Gradients $g_i$ and hessians $h_i$ accumulate into discrete bins.
2. **Split Gain Maximization:** The learner greedily selects feature $j^*$ and threshold $\theta^*$ maximizing gain.
3. **Cascading Structural Divergence:** Replacing one record can flip a split threshold or split feature at an internal node, altering the routing of all other training records.
4. **Inter-Tree Cascade:** Residuals from modified predictions propagate through subsequent boosting rounds.
5. **Conclusion:** For an unconstrained LightGBM booster, **leaf-value clipping alone does not bound the $L_2$ global sensitivity of the complete model**. Record-level sensitivity of the trained booster is unbounded unless tree structures are fixed independently of private data or split selection itself is randomized via a DP mechanism.

---

### 2.2 Conservative Fixed-Topology Leaf-Vector Bound

#### Precise Scope Statement

> [!IMPORTANT]
> The bound derived below is **strictly conditional on two idealized, counterfactual requirements**:
> 1. **Identical, fixed public tree topology $\mathcal{T}$:** Number of trees $T$, leaves per tree $L_t$, all split features, all split thresholds, and all branching decisions are assumed identical fixed constants for both $D$ and $D'$.
> 2. **Fixed vector dimension:** $L_{\text{total}} = \sum_{t=1}^{T} L_t$ is assumed identical for both $D$ and $D'$.
>
> **Why this does NOT establish record-level sensitivity or DP for the actual released LightGBM model:**
> - In Phase 4, the topology $\mathcal{T}$ was **learned greedily from private training data** and varies across neighbouring datasets.
> - In Phase 4, $L_{\text{total}}$ itself can vary between neighbouring datasets (e.g., if early stopping or minimum-gain pruning produces fewer leaves or trees).
> - Split features, thresholds, and routing paths remain completely unperturbed and therefore expose information about private training records.
>
> Consequently, $\Delta_2$ below is **only a conditional upper bound on a fixed-dimension clipped leaf vector under fixed public topology**, used solely to calibrate empirical Gaussian noise magnitudes ($\sigma^*$) in our privacy-utility stress-test.

#### Required Assumptions (For Calibration Bound Only):
- **A1 (Fixed Public Topology):** $\mathcal{T}$ and $L_{\text{total}}$ are fixed and treated as public constants.
- **A2 (Uniform Leaf Clamping):** $\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l))$ for all $l \in \{1, \dots, L_{\text{total}}\}$.
- **A3 (Worst-Case Coordinate Shift):** $|\tilde{v}_l(D) - \tilde{v}_l(D')| \le 2 C_{\text{leaf}}$ for any $D \sim_{\text{rec}} D'$ conditioned on fixed topology $\mathcal{T}$.

#### Derivation:
$$\Delta_2(\mathbf{v}) = \sup_{D \sim_{\text{rec}} D'} \|\mathbf{v}(D) - \mathbf{v}(D')\|_2 \le \sqrt{\sum_{l=1}^{L_{\text{total}}} (2C_{\text{leaf}})^2} = 2C_{\text{leaf}}\sqrt{L_{\text{total}}}$$

$$\boxed{\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}} \quad \text{(nominal bound conditional on fixed topology and fixed } L_{\text{total}}\text{)}}$$

---

## 3. Per-Booster Dynamic Sensitivity & Analytical Gaussian Calibration

Because each client booster $k$ under partition type $p \in \{\text{iid}, \text{non\_iid}\}$ is an independent trained artifact, its leaf count $L_{\text{total}}^{(p,k)} = \sum_{t=1}^{T^{(p,k)}} L_t^{(p,k)}$, sensitivity $\Delta_2^{(p,k)}$, and calibrated noise scale $\sigma^{*(p,k)}(\epsilon, \delta)$ **must be computed and recorded separately per client booster** — never collapsed across clients into a single ensemble scalar.

| Client Booster | Partition | Trees ($T$) | Total Leaves $L_{\text{total}} = \sum L_t$ | Leaf Std |
|:---|:---:|:---:|:---:|:---:|
| `models/federated/iid/client_0_booster.txt` | IID | 150 (observed) | **4,650** (observed) | 0.050 |
| `models/federated/iid/client_1_booster.txt` | IID | 150 (observed) | **4,650** (observed) | 0.052 |
| `models/federated/iid/client_2_booster.txt` | IID | 150 (observed) | **4,650** (observed) | 0.051 |
| `models/federated/non_iid/client_0_booster.txt` | Non-IID | TBV | TBV | TBV |
| `models/federated/non_iid/client_1_booster.txt` | Non-IID | TBV | TBV | TBV |
| `models/federated/non_iid/client_2_booster.txt` | Non-IID | TBV | TBV | TBV |

*TBV = To Be Validated dynamically via `booster.dump_model()` during Phase 5 execution.*

### 3.1 Analytical Gaussian Noise Calibration (Per Client Booster)
For each booster $(p, k)$, given its dynamically extracted $L_{\text{total}}^{(p,k)}$ and clipping bound $C_{\text{leaf}} = 2.0$:
$$\Delta_2^{(p,k)} = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}^{(p,k)}}$$
Using the Analytical Gaussian Mechanism (Balle & Wang, ICML 2018) with $\delta = 10^{-5}$:
$$\Phi\!\left(\tfrac{\Delta_2^{(p,k)}}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2^{(p,k)}}\right) - e^\epsilon \Phi\!\left(-\tfrac{\Delta_2^{(p,k)}}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2^{(p,k)}}\right) = \delta$$

For the observed IID case ($L_{\text{total}} = 4{,}650 \implies \Delta_2 = 272.76$):

| Nominal $\epsilon$ | $\sigma^*$ (when $L_{\text{total}} = 4{,}650$) | Empirical Leaf Std (Client 0) | $\sigma^* / \text{Std}$ |
|:---:|:---:|:---:|:---:|
| $1.0$ | $1{,}017.57$ | $0.050$ | $20{,}351\times$ |
| $5.0$ | $243.27$ | $0.050$ | $4{,}865\times$ |
| $10.0$ | $136.35$ | $0.050$ | $2{,}727\times$ |
| $50.0$ | $40.85$ | $0.050$ | $817\times$ |

> [!CAUTION]
> **Noise-to-Signal Ratio Reality:** When $L_{\text{total}} = 4{,}650$, $\sigma^*$ is $817\times$ to $20{,}351\times$ larger than the leaf signal std ($\approx 0.05$). We anticipate severe utility disruption under this calibration. This is stated a priori as an expected experimental phenomenon and will be reported honestly.

---

## 4. Scaler Coupling Audit & Invalidation of Parallel Composition

### 4.1 Central Scaler Coupling
In `data_processing/preprocess.py` (lines 101–103), `StandardScaler` is fitted centrally on all 13,054 training rows (`models/baseline/preprocessor.joblib`) before partitioning, and writes pre-scaled matrices to `dataset/processed/train.csv` and `dataset/processed/test.csv`. Replacing one record changes global $\mu_j$ and $\sigma_j$, shifting normalized inputs for every client. This violates the disjoint-dependence premise ($\mathcal{M}_k(D) = \mathcal{M}_k(D_k)$) of McSherry's Parallel Composition Theorem.

### 4.2 Formal Withdrawal of Global Epsilon Accounting
We formally withdraw any claim of $\epsilon_{\text{global}} = \max_k \epsilon_k$. Nominal $\epsilon$ is recorded per client strictly as a **local noise-calibration parameter under fixed-topology assumptions**, not a global, record-level, or model-level DP guarantee.

### 4.3 Conditions Required for Legitimate Parallel Composition
1. Each client fits its own `StandardScaler` exclusively on its local partition.
2. Features are normalized using data-independent domain bounds.
3. Global scaling statistics are released via a formal DP mechanism prior to local training.

---

## 5. Multi-Seed Statistical Design: Partition-Specific CRN

### 5.1 CRN Purpose — Experimental Pairing Only

> [!IMPORTANT]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.** It does not alter $(\epsilon, \delta)$ calibration parameters and provides zero privacy protection. Sharing base vector $\mathbf{Z}_{p, s, k}$ across $\epsilon$ regimes within a fixed `(partition_type=p, seed=s, client_id=k)` removes directional noise variance when comparing $\epsilon$ magnitudes.

### 5.2 Partition-Specific Generator Design (`SeedSequence` + `default_rng`)
To avoid global RNG state mutation (`numpy.random.seed()`), guarantee dimension safety when `L_total` differs across IID and Non-IID boosters, and avoid artificial coupling across distinct partition experiments:

- **Partition Policy (Explicit Choice):** IID (`partition_code = 0`) and Non-IID (`partition_code = 1`) experiments use **separate partition-specific CRN streams**.
  - *Justification:* IID and Non-IID client boosters have distinct data-dependent tree topologies, different split paths, and potentially different total leaf counts $L_{\text{total}}$. Sharing a raw vector across unrelated tree structures provides no valid coordinate-by-coordinate variance reduction and fails if dimensions differ. CRN pairing is therefore defined strictly **within each partition across $\epsilon$ regimes**.
- For partition $p \in \{\text{iid} \mapsto 0,\; \text{non\_iid} \mapsto 1\}$, seed $s \in \{42, 43, 44, 45, 46\}$, and client $k \in \{0, 1, 2\}$:
  $$\text{ss}_{p,s,k} = \text{SeedSequence}([\text{partition\_code}(p), s, k]), \qquad \text{rng}_{p,s,k} = \text{default\_rng}(\text{ss}_{p,s,k})$$
- Draw one base standard-normal vector of dynamic length $L_{\text{total}}^{(p,k)}$:
  $$\mathbf{Z}_{p,s,k} = \text{rng}_{p,s,k}.\text{standard\_normal}\!\left(L_{\text{total}}^{(p,k)}\right) \sim \mathcal{N}\!\left(\mathbf{0}, \mathbf{I}_{L_{\text{total}}^{(p,k)}}\right)$$
- **Reuse within `(partition, seed, client)` across $\epsilon$:**
  $$\mathbf{\xi}_{\epsilon, p, s, k} = \sigma_{p,k}^*(\epsilon) \cdot \mathbf{Z}_{p,s,k}, \qquad \mathbf{v}_{\epsilon, p, s, k} = \tilde{\mathbf{v}}_{p,k} + \mathbf{\xi}_{\epsilon, p, s, k}$$

### 5.3 $\epsilon = \infty$ Definition
$\epsilon = \infty$ is explicitly defined as: apply leaf clamping $C_{\text{leaf}} = 2.0$ with **zero Gaussian noise** ($\sigma^* = 0.0$), producing $\mathbf{v}_{\infty, p, s, k} = \tilde{\mathbf{v}}_{p,k}$. This is the Tier 2 deterministic clipped reference and does not represent a privacy regime.

### 5.4 Paired Statistical Comparison & 5-Seed Power Limitations
For matched pairs sharing `(partition, seed)` across $\epsilon_A$ and $\epsilon_B$:
$$\Delta_{\text{F1}, p, s}(\epsilon_A, \epsilon_B) = \text{F1}(p, \epsilon_A, s) - \text{F1}(p, \epsilon_B, s)$$

> [!WARNING]
> **Five-Seed Statistical Power Limitation (Exact Wilcoxon Bound):**
> With $M = 5$ paired seeds (`[42, 43, 44, 45, 46]`), all empirical statistics are strictly **preliminary feasibility findings**:
> - For the two-sided **Wilcoxon signed-rank test** with $M = 5$ non-zero pairs, there are $2^5 = 32$ equiprobable sign assignments under $H_0$. Even in the extreme case where all 5 pairs share the same sign ($W = 0$), the minimum achievable two-sided $p$-value is:
>   $$p_{\min} = 2 \times \left(\frac{1}{2}\right)^5 = \frac{2}{32} = \mathbf{0.0625} > 0.05$$
>   Therefore, **Wilcoxon signed-rank results with five pairs CANNOT establish statistical significance at the conventional two-sided $\alpha = 0.05$ level**.
> - The paired Student's $t$-test ($df = 4$, $t_{0.025, 4} = 2.776$) likewise has low statistical power and depends on normality of paired differences.
>
> All $p$-values and 95% confidence intervals at $M = 5$ are reported strictly as **descriptive preliminary diagnostics**.

---

## 6. Summary of Formal Scope & Accepted Nomenclature

| Item | Accepted Position |
|:---|:---|
| **Study title** | "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis" |
| **Sensitivity bound** | $\Delta_2^{(p,k)} \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}^{(p,k)}}$, computed per booster and valid strictly as a nominal calibration bound conditional on fixed topology and fixed $L_{\text{total}}$ |
| **Record-level / Model-level DP** | **Not established** for actual data-dependent LightGBM models |
| **Patient-level DP** | **Not established**; group-privacy formula shown as hypothetical illustration only |
| **Epsilon status** | Nominal noise-calibration parameter under fixed-topology assumptions; not a DP guarantee |
| **Epsilon = infinity** | Clipped zero-noise reference (Tier 2); not a privacy regime |
| **CRN & RNG** | Partition-specific `SeedSequence([partition_code, s, k])` + `default_rng`; shares $\mathbf{Z}_{p,s,k}$ across $\epsilon$ within each `(partition, seed, client)` for variance reduction only |
| **Statistical testing ($M=5$)** | Preliminary only; two-sided Wilcoxon with 5 pairs has $p_{\min} = 0.0625 > 0.05$ and cannot establish $\alpha = 0.05$ significance |
| **Parallel composition** | Formally withdrawn due to centralized `StandardScaler` coupling |
