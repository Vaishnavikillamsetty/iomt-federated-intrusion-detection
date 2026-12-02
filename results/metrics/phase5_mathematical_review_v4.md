# Phase 5 Mathematical Review & Privacy Sensitivity Derivation (v4)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Formal Mathematical Review & Sensitivity Derivation (v4)  
**Date:** November 30, 2026  
**Status:** Scaler Coupling Audited, Parallel Composition Withdrawn, CRN Paired Design Formulated — Awaiting Final Approval  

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
>
> In IoMT healthcare sensor streams (such as the WUSTL-EHMS-2020 dataset), a physiological monitor continuously transmits biometric telemetry, producing dozens to thousands of correlated packet records per patient ($K_{\text{patient}} \gg 1$).
> If an adversary observes multiple telemetry packets originating from a single patient, record-level perturbation does not prevent Bayesian reconstruction of longitudinal vital signs because differential privacy bounds degrade exponentially by a factor of $e^{K_{\text{patient}} \cdot \epsilon}$ under group privacy.
> Establishing true **Patient-Level Differential Privacy** requires group adjacency ($D \sim_{\text{pat}} D'$ where all records of a given patient are simultaneously modified), which scales sensitivity by the burst size $K_{\text{patient}}$, yielding noise of such massive scale that model utility collapses entirely for medium-sized clinical datasets.
> **We explicitly state that this research investigates record-level sensitivity only.**

---

## 2. Derivation of Conservative Sensitivity for LightGBM Ensembles

### 2.1 Why Unconstrained LightGBM Has Unbounded Global Sensitivity
In standard gradient-boosted decision tree (GBDT) training, decision trees are grown greedily:
1. **Histogram Gradient Binning:** Gradients $g_i$ and hessians $h_i$ are accumulated into discrete histogram bins.
2. **Split Gain Maximization:** The learner selects the feature $j^*$ and numerical threshold $\theta^*$ maximizing gain $\Delta \mathcal{L}$.
3. **Cascading Structural Divergence:** Replacing a single record $z_k$ alters histogram bin sums, potentially shifting a split threshold $\theta^*$ or flipping the chosen split feature $j^*$ at an internal node. This alters the routing of other training records into subtrees.
4. **Inter-Tree Cascade:** In subsequent boosting rounds $t \in \{2, \dots, T\}$, residuals cascade unpredictably across trees.
5. **Conclusion:** For an unconstrained LightGBM booster, **clipping leaf values alone DOES NOT bound the $L_2$ global sensitivity of the complete model or even of a single tree**. Global sensitivity is mathematically unbounded unless tree structures are fixed or split selection is privatized via randomized exponential mechanisms.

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
> The true signal in each leaf has a standard deviation of only $\approx 0.05$.
> Because the leaf vector dimension is $4,650$, the conservative $L_2$ sensitivity is $\approx 272.76$.
> Calibrating Gaussian noise to this joint sensitivity yields standard deviations ($\sigma^* \ge 40.85$) that are **hundreds to thousands of times larger than the signal itself**.
> When Gaussian noise of this magnitude is added to leaves, the sum of 150 trees will be dominated by random noise, pushing sigmoid inputs to extreme positive or negative numbers.
> **We predict that under this conservative bound, detection utility will be severely disrupted.**
> In accordance with scientific integrity, we do NOT change the mathematical bound to force higher accuracy; we run the experiment honestly and report the true empirical degradation.

---

## 4. Scaler Coupling Audit & Invalidation of Parallel Composition

### 4.1 Inspection of Preprocessing Pipeline
We audited the actual data preprocessing implementation in `data_processing/preprocess.py`:
- In lines 101–103 of `preprocess.py`:
  ```python
  self.scaler = StandardScaler()
  X_train_scaled = self.scaler.fit_transform(X_train)
  ```
  The `StandardScaler` is fitted centrally on the entire training set ($N = 13,054$ samples) to compute global feature means $\mu_j$ and global standard deviations $\sigma_j$ across all features $j \in \{1, \dots, 31\}$.
- In `federated_learning/partitioner.py`:
  The clients load `dataset/processed/train.csv`, which already contains these centrally scaled values.

### 4.2 Why Central Scaler Fitting Couples Clients Across Partitions
Let $D = \bigcup_{k=1}^K D_k$ be the partitioned training data.
The standardized feature value for record $i$ on feature $j$ is:
$$\tilde{x}_{i,j} = \frac{x_{i,j} - \mu_j(D)}{\sigma_j(D)}$$
where:
$$\mu_j(D) = \frac{1}{|D|} \sum_{m \in D} x_{m,j}, \quad \sigma_j(D) = \sqrt{\frac{1}{|D|} \sum_{m \in D} (x_{m,j} - \mu_j(D))^2}$$

Now consider replacing a single record $z_a \in D_1$ on Client 1 with $z_a'$.
- This replacement changes the global training mean: $\mu_j(D') = \mu_j(D) + \frac{x'_{a,j} - x_{a,j}}{|D|}$.
- It also changes the global standard deviation: $\sigma_j(D') \neq \sigma_j(D)$.
- Consequently, for **every single record $z_b \in D_2$ on Client 2**, its input feature value becomes:
  $$\tilde{x}_{b,j}' = \frac{x_{b,j} - \mu_j(D')}{\sigma_j(D')} \neq \tilde{x}_{b,j}$$
- Because the input training samples of Client 2 have shifted, Client 2's gradient histograms, split selection, tree topology, and terminal leaf outputs all shift in response to a change in Client 1's record!

### 4.3 Breakdown of Parallel Composition
McSherry's Parallel Composition Theorem states that if randomized mechanisms $\mathcal{M}_1, \dots, \mathcal{M}_K$ operate on strictly **disjoint datasets** $D_1, \dots, D_K$, the overall privacy cost is $\max_k \epsilon_k$.
However, the formal premise of parallel composition is that:
$$\mathcal{M}_k(D) = \mathcal{M}_k(D_k)$$
where mechanism $\mathcal{M}_k$ depends **strictly and exclusively** on the records in partition $D_k$.

Because the central `StandardScaler` couples all client datasets:
$$\mathcal{M}_k(D) = \mathcal{M}_k(D_k; \boldsymbol{\mu}(D), \boldsymbol{\sigma}(D))$$
Replacing one record in partition $D_1$ alters the inputs to $\mathcal{M}_2, \dots, \mathcal{M}_K$.
**Therefore, standard parallel composition DOES NOT hold across clients in our setup.**
Claiming parallel composition based solely on row-index partition assignment is mathematically invalid when client feature matrices are coupled through centralized normalization.

### 4.4 Exact Conditions Required for Legitimate Parallel Composition
Parallel composition across federated clients would hold if and only if one of the following conditions were met:
1. **Locally Fitted Scalers:** Each client $k$ fits its own `StandardScaler` strictly on its local partition $D_k$, with zero parameter exchange.
2. **Data-Independent Static Normalization:** Features are scaled using fixed domain bounds (e.g. min-max bounds derived from network protocol RFC specifications or physiological limits, such as Port $\in [0, 65535]$, Heart Rate $\in [30, 220]$) without computing empirical sample statistics.
3. **Differentially Private Scalers:** Global means and variances are computed and released via a differentially private vector mechanism before local training.

### 4.5 Formal Withdrawal of Global Epsilon Accounting
Because our existing Phase 4 federated models were trained on data scaled by a central `StandardScaler`, **we formally withdraw the claim of an end-to-end global parallel-composition privacy bound $\epsilon_{\text{global}} = \max_k \epsilon_k$**.
In Phase 5:
- We report $\epsilon$ **strictly as a local conditional noise-calibration parameter for each client's individual leaf vector**.
- We do **not** claim a system-wide global differential privacy guarantee across the federated ensemble.

---

## 5. Multi-Seed Statistical Design: Common Random Numbers (CRN)

### 5.1 Motivation for Common Random Numbers
In stochastic perturbation experiments, evaluating different noise levels $\epsilon$ with independent random seeds introduces random variance in the *direction* of the perturbation vector $\mathbf{\xi} \in \mathbb{R}^{4650}$.
If independent seeds are used for each $\epsilon$, an observed difference $\text{F1}(\epsilon_1) - \text{F1}(\epsilon_2)$ may reflect random noise orientation rather than the effect of noise scale $\sigma^*(\epsilon)$.

### 5.2 Mathematical Formulation of CRN Paired Perturbation
To isolate the effect of noise magnitude from directional noise variance, we implement the **Common Random Numbers (CRN)** paired design:
1. For each experimental seed $s \in \{42, 43, 44, 45, 46\}$, sample a **fixed standard Gaussian base perturbation vector**:
   $$\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$$
2. For each evaluated nominal privacy regime $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, scale the exact same base vector by the calibrated noise standard deviation $\sigma^*(\epsilon)$:
   $$\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$$
3. Construct the perturbed leaf vector:
   $$\mathbf{v}_{\epsilon, s} = \tilde{\mathbf{v}} + \mathbf{\xi}_{\epsilon, s} = \tilde{\mathbf{v}} + \sigma^*(\epsilon) \cdot \mathbf{Z}_s$$

### 5.3 Paired Statistical Testing
Under CRN, runs across different $\epsilon$ levels sharing seed $s$ form **matched pairs**.
For any two budget levels $\epsilon_A$ and $\epsilon_B$ (e.g. $\epsilon = 50.0$ vs $\epsilon = 10.0$), the paired metric difference for seed $s$ is:
$$\Delta_{\text{F1}, s}(\epsilon_A, \epsilon_B) = \text{F1}(\epsilon_A, s) - \text{F1}(\epsilon_B, s)$$
We evaluate these differences using:
- **Paired Student's $t$-test:** Testing the null hypothesis $H_0: \mathbb{E}[\Delta_{\text{F1}}] = 0$.
- **Wilcoxon Signed-Rank Test:** Non-parametric alternative robust to non-normal metric differences.

This paired design eliminates directional variance across seeds and directly tests whether reducing the nominal noise scale yields a statistically detectable change in detection performance.

---

## 6. Summary of Formal Scope & Accepted Nomenclature

1. **Title:** "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis".
2. **Parameter Classification:** $\epsilon$ is a **nominal noise-calibration parameter** for the leaf vector under fixed public topology, NOT an unconditional model-level DP guarantee.
3. **No Unwarranted Generalization:** We make no claim of patient-level privacy, full GBDT differential privacy, or global parallel composition across centrally scaled clients.
4. **Transparency Commitment:** The large noise scales ($\sigma^* \gg \text{std}_{\text{leaf}}$) and resulting utility degradation will be reported honestly as an empirical research finding.
