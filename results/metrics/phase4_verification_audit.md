# Phase 4 Verification Audit Report — Before Phase 5

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Date:** November 30, 2026  
**Status:** Verification Audit Completed — Awaiting User Review before Phase 5  

---

## 1. Flower Framework Implementation Audit

### Verified Facts
- **Installed Flower Version:** `flwr == 1.30.0`
- **Installed LightGBM Version:** `lightgbm == 4.7.0`
- **APIs Used:**
  - `flwr.client.NumPyClient` as base class for simulated IoMT clients in `federated_learning/client.py`.
  - `flwr.server.strategy.Strategy` as base class for custom aggregation strategy in `federated_learning/strategy.py`.
  - Flower common protocol structures: `FitIns`, `FitRes`, `Parameters`, `ndarrays_to_parameters`, `parameters_to_ndarrays`, `Status`.
- **Execution Flow:**
  1. `IoMTFlowerClient` instances (Clients 0, 1, 2) are initialized with their private data partitions (`X_train`, `y_train`).
  2. Each client trains its local LightGBM classifier independently on private local data.
  3. Client model booster is serialized to UTF-8 bytes and encoded into Flower `FitRes` parameters alongside `num_examples` ($n_k$).
  4. `FedSoftVotingStrategy.aggregate_fit()` receives client `FitRes` objects, extracts model byte arrays, reconstructs LightGBM `Booster` objects, and computes sample-based weights $w_k = \frac{n_k}{N}$.
  5. Assembled boosters and weights are saved to disk under `models/federated/{iid, non_iid}/`.
- **Execution Architecture Clarification:**
  - The current simulation executes in-process using Flower's object and message structures (`FitIns`, `FitRes`, `Strategy.aggregate_fit`) rather than spawning distributed background gRPC network daemons via `fl.server.start_server` / `fl.simulation.start_simulation`.
  - This design was chosen for Windows compatibility and fast, deterministic execution on local testbeds without port conflicts, while strictly adhering to Flower's message interface.
- **Reproducible Commands:**
  ```powershell
  # 1. Run partitioner and save manifests
  .\.venv\Scripts\python -m federated_learning.partitioner

  # 2. Run all federated unit tests
  .\.venv\Scripts\python tests/test_federated.py

  # 3. Run complete federated server training and evaluation
  .\.venv\Scripts\python -m federated_learning.server
  ```

---

## 2. Aggregation & Ensemble Verification

### Verified Facts
- **Mathematical Aggregation Rule:**
  $$P_{\text{global}}(y=1 \mid x) = \sum_{k=0}^{K-1} w_k \cdot P_k(y=1 \mid x), \quad \text{where } w_k = \frac{n_k}{\sum_{j} n_j}$$
- **Weight Normalization:** In `ensemble.py`, weights are verified and explicitly normalized ($w_0 + w_1 + w_2 = 1.0$).
  - IID Setup: $w_0 = 0.333389$, $w_1 = 0.333308$, $w_2 = 0.333308$ (Sum = 1.0).
  - Non-IID Setup: $w_0 = 0.355217$, $w_1 = 0.363490$, $w_2 = 0.281293$ (Sum = 1.0).
- **Probability Alignment:** LightGBM `booster.predict()` natively outputs the posterior probability of class 1 ($P(y=1 \mid x)$). Column index alignment was confirmed across all client boosters.
- **Feature Alignment:** All client models are fitted on identical 31 features in the exact same column order (`Flgs`, `Sport`, ..., `ST`).
- **Probability Calibration Review:**
  - Because LightGBM optimizes binary cross-entropy (logloss) with balanced class weights, its uncalibrated sigmoid outputs are reasonably well-ranked (ROC-AUC $\ge 0.974$).
  - However, under severe Non-IID skew, client models have different base rates. Calibrating client probabilities (e.g., via Platt scaling on local validation splits) prior to ensembling could further improve Non-IID recall.
- **Taxonomy Clarification:**
  - **This approach MUST be described as a Federated Soft-Voting Ensemble, NOT FedAvg.**
  - Naive FedAvg (averaging weights) is invalid for decision trees. This approach preserves client model independence and aggregates predictions at inference time.

---

## 3. Group/Session Split Evaluation Audit

### Critical Finding & Leakage Correction
- **Discrepancy Uncovered:** In the initial ad-hoc session-group check reported in Phase 4, the score jumped to 44.06% F1 because the tested IID boosters had been trained on `train.csv` from the random stratified split. That `train.csv` contained samples from the same temporal bursts as the group test set, introducing cross-session data leakage!
- **Strict Leakage-Free Re-evaluation:**
  We re-ran a mathematically fair group-split experiment:
  1. Identical held-out test rows: 3,639 samples (216 attacks) belonging to completely unseen attack bursts.
  2. Training pool: 12,679 samples belonging strictly to training bursts.
  3. Preprocessing (StandardScaler) fitted **strictly on the 12,679 training samples**.
  4. Client partitions formed **strictly by splitting the 12,679 training samples** across 3 clients.

### Leakage-Free Group-Split Comparison Results:

| Metric | Centralized Group-Split | Federated IID Group-Split | Difference |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 81.31% | **86.29%** | +4.98% |
| **Precision** | 11.72% | **16.71%** | +4.99% |
| **Recall** | 32.87% | **32.87%** | 0.00% |
| **F1-Score** | 17.27% | **22.15%** | +4.88% |
| **ROC-AUC** | 0.6073 | **0.6447** | +0.0374 |
| **False Positives** | 535 | **354** | **-181 false alarms** |
| **False Negatives** | 145 | 145 | 0 |

### Technical Conclusion:
- Out-of-session generalization is inherently limited on WUSTL-EHMS-2020 because attackers alter ephemeral source ports and packet timings across bursts.
- Federated ensembling reduces false alarms (FPR drops from 15.63% to 10.34%), leading to a modest F1 improvement (17.27% $\rightarrow$ 22.15%).
- **However, we do NOT claim that federated learning solves out-of-session burst generalization.** Recall remains constrained at 32.87%. This underscores why cross-dataset evaluation with CICIoMT2024 is scientifically necessary.

---

## 4. Recalculated Test Metrics (Random Stratified Split)

Evaluated on the authoritative 3,264 held-out test samples (`test.csv`):

| Metric | Centralized Baseline | Federated IID Ensemble | Federated Non-IID Ensemble |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **97.15%** | 95.68% | 94.82% |
| **Precision** | 87.26% | 85.45% | **92.86%** |
| **Recall** | **90.46%** | 78.97% | 63.57% |
| **Attack F1** | **88.84%** | 82.08% | 75.47% |
| **Macro F1** | **93.60%** | 89.81% | 86.29% |
| **ROC-AUC** | **0.9881** | 0.9746 | 0.9762 |
| **FPR** | 1.891% (54 FP) | 1.926% (55 FP) | **0.701% (20 FP)** |
| **FNR** | 9.535% (39 FN) | 21.027% (86 FN) | 36.430% (149 FN) |
| **Per-Sample Latency** | **0.0049 ms** | 0.0261 ms | 0.0261 ms |
| **Communication Size** | 0 KB | 1,527.58 KB (~509 KB/client) | 1,527.13 KB (~509 KB/client) |

### Training Time Verification:
- **Sequential Sum of Client Training:** ~1.48 seconds across 3 clients.
- **Estimated Parallel Wall-Clock Time:** ~0.50 seconds (longest single client training run).
- Both are significantly lower than centralized baseline training (4.36 seconds) because each client trains on a smaller data partition (4,351 vs 13,054 samples).

---

## 5. Differential Privacy Feasibility Review

### A. What Information is Exposed by LightGBM Tree Artifacts?
When a client transmits a LightGBM booster string:
1. **Split Features:** Names of features chosen for splits (e.g. `Heart_rate`, `Temp`, `Sport`).
2. **Split Thresholds:** The exact numeric cutoff values (e.g. `Heart_rate > 115.5`). If a rare patient in the training set had an extreme clinical outlier, an unregularized split threshold can directly mirror that patient's measurement.
3. **Tree Topology:** Depth, structure, and leaf sample counts.
4. **Leaf Outputs:** The raw gradient/hessian ratio values before sigmoid activation.

### B. Is Leaf-Value Perturbation Alone Formally Valid DP?
**NO.** Adding noise only to leaf values does **NOT** provide a formally valid Differential Privacy guarantee for tree-based models.
- **Mathematical Reason:** In tree learning, split feature selection and split threshold selection are calculated directly from private training records (via histogram-based gradient sum evaluations).
- If split thresholds are selected without noise, an adversary can reconstruct private boundary information from the tree structure alone, even if leaf predictions are noisy.
- Published literature (e.g. Li et al., KDD 2020) confirms that true tree-level DP requires:
  1. Noisy split candidate selection using the **Exponential Mechanism**.
  2. Noisy histogram binning.
  3. Noisy leaf estimation using the **Gaussian/Laplace Mechanism**.

### C. Sensitivity & Composition Formulations:
- **Adjacency Definition:** Record-level adjacency ($D, D'$ differ by one network packet / patient record).
- **Leaf Sensitivity:** For a leaf with $L_2$ regularized objective $\lambda$ and clipped gradient bound $C$:
  $$\Delta_2 = \frac{C}{\lambda + \gamma}$$
- **Composition Accountant:** Over $T$ trees per client across rounds, privacy loss composes according to Renyi Differential Privacy (RDP) or the Moments Accountant:
  $$\epsilon(\delta) = \sum_{t=1}^T \epsilon_t + \sqrt{2 \ln(1/\delta) \sum \epsilon_t^2}$$

### D. Recommended Defensible Approach for Phase 5:
To remain scientifically honest and technically sound without catastrophic utility loss:
1. **Option 1: Empirical Leaf-Output Perturbation with Bounded Sensitivity:**
   - Implement leaf clipping to bound output sensitivity $\Delta$.
   - Add calibrated Gaussian noise $\mathcal{N}(0, \sigma^2)$ where $\sigma = \frac{\Delta \sqrt{2 \ln(1.25/\delta)}}{\epsilon}$.
   - **Research Transparency:** Explicitly document in the dissertation that this provides **Leaf-Level Output Differential Privacy**, but does not protect split thresholds against structural inversion attacks.
2. **Option 2: Server-Side Differentially Private Aggregation:**
   - Add calibrated Laplace/Gaussian noise directly to the ensembled prediction probabilities at the server level, providing formal DP guarantees for downstream consumers under post-processing invariance.
3. **Privacy-Utility Trade-off Evaluation:**
   - Evaluate model F1-score across a sweep of privacy budgets: $\epsilon \in \{1.0, 5.0, 10.0, 50.0, \infty\}$.

---

## 6. Audit Conclusion & Sign-Off

- **Verified Facts:** All random-split metrics and manifests are verified and reproducible.
- **Discrepancies Identified and Corrected:** The earlier ad-hoc session-group split evaluation contained session leakage; the clean, leakage-free group-split evaluation has been recalculated and documented.
- **Flower Status:** In-process Flower NumPyClient / Strategy coordination verified.
- **Privacy Status:** Formally documented that leaf-value perturbation alone is an empirical mitigation, setting realistic expectations for Phase 5.

**Execution stopped as requested. Awaiting user review and authorization before proceeding to Phase 5.**
