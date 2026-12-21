# Phase 5 Mathematical Review & Sensitivity Derivation

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Rigorous Privacy Theory & Mathematical Derivation  
**Date:** November 30, 2026  
**Status:** Theoretical Foundation — Awaiting Review Before Phase 5 Coding  

---

## 1. Adjacency Models & Sensitivity in Gradient Boosted Decision Trees

### 1.1 Adjacency Definition
In Differential Privacy (DP), privacy is defined with respect to neighboring datasets. We formally define:
- **Add/Remove-One Adjacency ($D \sim D'$):**
  Datasets $D$ and $D'$ differ by adding or removing a single record:
  $$|D \triangle D'| = 1 \iff (D' = D \cup \{z\} \quad \text{or} \quad D = D' \cup \{z\})$$
  where $z = (x_i, y_i)$ represents a single IoMT network flow record with patient telemetry.
- **Replace-One Adjacency ($D \sim_{\text{rep}} D'$):**
  Datasets $D$ and $D'$ have the same sample size $|D| = |D'| = N$ and differ in exactly one record:
  $$|D \setminus D'| = 1 \quad \text{and} \quad |D' \setminus D| = 1$$

In healthcare intrusion detection, **Replace-One Adjacency** is preferred when evaluating fixed-batch training on IoMT nodes, while **Add/Remove-One Adjacency** is standard for open data streams. In this review, derivations are established under **Replace-One Adjacency** ($|D| = N$).

---

### 1.2 How a Single Record Influences Ordinary LightGBM Trees

In standard LightGBM training, gradient boosted decision trees (GBDT) are grown greedily:

1. **Histogram Gradient Binning:**
   For feature $j$ and bin $b$, the histogram accumulates first- and second-order loss derivatives:
   $$G_{j,b} = \sum_{i \in I_b} g_i, \quad H_{j,b} = \sum_{i \in I_b} h_i$$
   where $g_i = p_i - y_i$ and $h_i = p_i(1 - p_i)$ for binary cross-entropy.
2. **Split Selection:**
   The algorithm selects the split point $(j^*, \theta^*)$ maximizing the gain:
   $$\Delta \mathcal{L} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$
3. **Cascading Structural Influence of One Record:**
   - **Step 1 (Histogram Perturbation):** Changing record $z_k$ alters $g_k$ and $h_k$ in the bin corresponding to $x_{k,j}$.
   - **Step 2 (Split Point Flip):** In continuous tabular distributions, a shift in $G_{j,b}$ can flip the winning split feature $j^*$ or threshold $\theta^*$.
   - **Step 3 (Topology Divergence):** Once an internal node changes its split threshold, all downstream routing changes. Records that previously went left now go right. Subtree structures on $D$ and $D'$ can diverge completely.
   - **Step 4 (Inter-Tree Gradient Cascades):** In boosted ensembling, tree $t$ fits the pseudo-residuals of trees $1, \dots, t-1$. A change in tree 1's topology alters predictions $\hat{y}^{(1)}(x_i)$, changing gradients $g_i^{(2)}$ for all records in tree 2, cascading across all $T$ trees in the booster.

### 1.3 Formal Invalidation of Model-Level Sensitivity for Ordinary GBDT
> [!CAUTION]
> **Fundamental Mathematical Truth:**
> For an ordinary, unconstrained LightGBM booster, **clipping terminal leaf values alone DOES NOT bound the $L_2$ global sensitivity of the complete model or even of a single tree**.
>
> **Proof of Sensitivity Breakdown:**
> Let $f(x; D)$ be the prediction of a tree grown on $D$, and $f(x; D')$ on $D'$. Suppose on $D$, record $x$ falls into leaf $L_A$ with clipped value $+C$. If changing one record in $D$ flips an internal split threshold, record $x$ on $D'$ is routed to leaf $L_B$ with clipped value $-C$.
> Even though individual leaf values are clamped in $[-C, +C]$, the difference in output for query $x$ is:
> $$|f(x; D) - f(x; D')| = |(+C) - (-C)| = 2C$$
> Worse, across $T$ unconstrained boosted trees, the worst-case divergence between ensembles can reach $2T \cdot C$.
>
> **Conclusion:** A rigorous sensitivity bound $\Delta$ for the *complete model* cannot be established without privatizing or fixing the split selection and tree topology.

---

### 1.4 Conditional Leaf Sensitivity (Approach B Scope)

If we explicitly constrain our analysis to **Conditional Leaf Output Perturbation** (where the tree structure $\mathcal{T}$ and split thresholds are held fixed or treated as public):
- **Partitioning Property:** Every input $x$ belongs to exactly **one** leaf per tree:
  $$\sum_{l=1}^L \mathbb{I}(x \in R_l) = 1$$
- **Local Leaf Sensitivity:**
  In leaf $l$, the raw leaf score is $v_l = \frac{-\sum_{i \in I_l} g_i}{\sum_{i \in I_l} h_i + \lambda}$.
  If leaf values are clipped to $\tilde{v}_l = \text{clip}(v_l, -C_{\text{leaf}}, +C_{\text{leaf}})$, altering one training record changes the output of leaf $l$ by at most:
  $$\Delta_{\text{leaf}} = \frac{2 \cdot C_{\text{leaf}}}{\lambda + 1}$$
- **Tree-Level $L_2$ Sensitivity (Fixed Topology):**
  Because leaves within a single tree form a disjoint partition of feature space, one record affects at most one leaf. Thus:
  $$\|f_{\text{tree}}(\cdot; D) - f_{\text{tree}}(\cdot; D')\|_2 \le \Delta_{\text{leaf}}$$
- **Ensemble $L_2$ Sensitivity across $T$ trees (Fixed Topology):**
  $$\Delta_{\text{ensemble}, 2} = \sqrt{\sum_{t=1}^T \Delta_{\text{leaf}}^2} = \sqrt{T} \cdot \Delta_{\text{leaf}}$$

---

## 2. Gaussian Mechanism Calibration: Analytical Gaussian vs. RDP

### 2.1 Limitation of the Classic Heuristic Bound
The widely cited heuristic formula:
$$\sigma_{\text{classic}} = \frac{\Delta_2 \sqrt{2 \ln(1.25 / \delta)}}{\epsilon}$$
originates from Dwork & Roth (2014) and holds **strictly only for $\epsilon \in (0, 1)$**.
In practical privacy-utility sweeps (e.g. $\epsilon = 5.0, 10.0, 50.0$), applying this formula is mathematically invalid and yields incorrect noise calibration.

### 2.2 Analytical Gaussian Mechanism (Balle & Wang, ICML 2018)
For any global $L_2$ sensitivity $\Delta_2$, target $\epsilon > 0$, and $\delta \in (0, 1)$, the **Analytical Gaussian Mechanism** computes the exact necessary and sufficient noise scale $\sigma^*$ by solving:
$$\Phi\left( \frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) - e^\epsilon \Phi\left( -\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2} \right) = \delta$$
where $\Phi(t) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^t e^{-u^2/2} du$ is the standard normal CDF.
- When $\Delta_2$ is calibrated, $\sigma^*$ provides exact $(\epsilon, \delta)$-DP without heuristic approximations.

### 2.3 Rényi Differential Privacy (RDP) Accounting
For sequential composition over $T$ boosting trees:
- A mechanism adding Gaussian noise $\mathcal{N}(0, \sigma^2)$ to a query with $L_2$ sensitivity $\Delta_2$ satisfies Rényi Differential Privacy of order $\alpha > 1$ with divergence:
  $$\epsilon_{\text{RDP}}(\alpha) = \frac{\alpha \Delta_2^2}{2 \sigma^2}$$
- **Linear Composition across $T$ trees:**
  $$\epsilon_{\text{total}}(\alpha) = \sum_{t=1}^T \frac{\alpha \Delta_t^2}{2 \sigma_t^2} = \frac{T \alpha \Delta_2^2}{2 \sigma^2}$$
- **Conversion to $(\epsilon, \delta)$-DP:**
  $$\epsilon(\delta) = \min_{\alpha > 1} \left[ \frac{T \alpha \Delta_2^2}{2 \sigma^2} + \frac{\ln(1/\delta)}{\alpha - 1} \right]$$
  Solving for the optimal order $\alpha^* = 1 + \frac{\sqrt{2 \ln(1/\delta)}}{\sqrt{T} \Delta_2 / \sigma}$ gives:
  $$\epsilon = \frac{T \Delta_2^2}{2\sigma^2} + \frac{\sqrt{2 T \ln(1/\delta)} \Delta_2}{\sigma}$$

---

## 3. Multi-Client Federated Privacy Accounting

### 3.1 Parallel Composition across Clients
In our federated IoMT setting, training records are partitioned across 3 clients:
$$D = D_0 \cup D_1 \cup D_2, \quad \text{where } D_i \cap D_j = \emptyset \quad \forall i \neq j$$
- **Theorem (Parallel Composition):**
  If mechanisms $\mathcal{M}_0, \mathcal{M}_1, \mathcal{M}_2$ operate on disjoint subsets of data $D_0, D_1, D_2$, and each satisfies $(\epsilon, \delta)$-DP locally, the combined release:
  $$\mathcal{M}(D) = (\mathcal{M}_0(D_0), \mathcal{M}_1(D_1), \mathcal{M}_2(D_2))$$
  satisfies **$(\max_k \epsilon_k, \max_k \delta_k)$-DP**.
- **Practical Implication:** The privacy budget does NOT multiply across clients. If each client adds noise calibrated to its local sensitivity for $(\epsilon, \delta)$, the global federated release preserves $(\epsilon, \delta)$.

### 3.2 Sequential Composition across Federated Rounds
If the federated protocol executes $R$ iterative communication rounds where client models are updated and re-released using the same local data:
- Standard Sequential Composition: $\epsilon_{\text{total}} = R \cdot \epsilon_{\text{round}}$
- RDP Composition:
  $$\epsilon_{\text{total}}(\alpha) = R \cdot \epsilon_{\text{round}}(\alpha) = \frac{R \cdot T \cdot \alpha \Delta_2^2}{2 \sigma^2}$$

---

## 4. Reassessing Server-Side Prediction DP

### 4.1 Prediction-Level vs. Model-Level Privacy
- **Model-Level DP:** If the trained model $M$ satisfies $(\epsilon, \delta)$-DP with respect to dataset $D$, then by the **Post-Processing Property of DP**, any query evaluated on $M$ ($y = f(x; M)$) is automatically private with zero additional privacy loss.
- **Prediction Perturbation (Query-Level DP):** If $M$ is unperturbed (non-private), adding noise to predictions $P_{\text{global}}(x) + \mathcal{N}(0, \sigma_{\text{pred}}^2)$ attempts to protect training data at inference time.

### 4.2 Why Server-Side Prediction DP Fails for IoMT Intrusion Detection
1. **Sensitivity with respect to Training Set:**
   What is the sensitivity of $P_{\text{global}}(x; D)$ when $D \sim D'$?
   Because an unregularized LightGBM model can split differently on neighboring datasets, there exists an input $x$ such that $f(x; D) \approx 0.0$ and $f(x; D') \approx 1.0$.
   The global sensitivity of the prediction with respect to the training data is:
   $$\Delta_{\text{pred}} = \sup_{x, D \sim D'} |P(x; D) - P(x; D')| = 1.0$$
2. **Catastrophic Query Budget Exhaustion:**
   Under query-level DP, each evaluated packet consumes privacy budget. For $Q$ network packets evaluated:
   $$\epsilon_{\text{total}} \approx \mathcal{O}(\sqrt{Q \ln(1/\delta)} \cdot \epsilon_{\text{query}})$$
   In real-time IoMT intrusion detection (processing 200,000 packets per second), evaluating just 10 seconds of traffic ($2 \times 10^6$ queries) completely exhausts any finite privacy budget, requiring $\sigma_{\text{pred}} \gg 1.0$, which destroys detection utility entirely.
3. **Conclusion:** Server-side prediction perturbation is mathematically and operationally unviable for real-time traffic monitoring. Privacy protection MUST be applied at the model/client artifact level.

---

## 5. Summary of Mathematical Limitations for Phase 5

1. Ordinary LightGBM cannot satisfy formal model-level DP via leaf perturbation alone because split features and split thresholds are derived from unperturbed private data.
2. Sensitivity bounds are valid strictly for leaf parameters conditioned on fixed tree topology.
3. The Analytical Gaussian Mechanism or RDP must replace the heuristic $\sqrt{2\ln(1.25/\delta)}/\epsilon$ formula when evaluating $\epsilon > 1.0$.
4. Parallel composition across disjoint client partitions prevents budget inflation across clients.
