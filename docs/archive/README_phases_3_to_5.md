# Earlier project phases (archived from README)

These sections described the project before the federated LightGBM + Flower + SecAgg+ + DP pipeline was added. They are kept for reference.

---

## 5. Dataset Information

* **Primary Dataset:** **WUSTL-EHMS-2020** (`dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv`), generated from the Washington University in St. Louis Enhanced Healthcare Monitoring System testbed (`dataset_inspection_summary.json`).
  * **Total Records:** `16,318` rows (`0` missing values, `0` exact duplicate rows) across `45` original columns.
  * **Class Breakdown:** `14,272` `normal` (`87.46%`), `1,124` `Spoofing` (`6.89%`), and `922` `Data Alteration` (`5.65%`) -> binary target `Label`: `14,272` benign (`0`) vs. `2,046` attack (`1`).
* **Stratified Processed Splits (`data_processing/preprocess.py`):**
  * **80% Training Split (`dataset/processed/train.csv`):** `13,054` rows, stratified on 3-class `Attack_Category_Code` with `random_state=42`.
  * **20% Held-Out Test Split (`dataset/processed/test.csv`):** `3,264` rows (`2,855` Normal, `409` Combined Attack: Spoofing + Data Alteration).
* **Auxiliary Folder:** `dataset/raw/CICIoMT2024/` is present for exploratory future work via `DataLoader.get_ciciomt_dir()` and is not consumed by current models.

---

## 6. Data Preprocessing

Implemented in `data_processing/cleaner.py`, `data_processing/preprocess.py`, and mirrored strictly at inference time in `backend/services/preprocessing_service.py`:
1. **Leakage Removal (5 columns):** Drops `SrcAddr`, `DstAddr`, `SrcMac`, `DstMac`, and `Packet_num` so models cannot memorize IP/MAC identifiers or capture packet order.
2. **Zero-Variance Removal (7 columns):** Drops `Dir`, `Dport`, `SrcGap`, `DstGap`, `DIntPktAct`, `dMinPktSz`, and `Trans`.
3. **Categorical & Port Normalization:** Resolves flow-analyzer port aliases in `Sport` (`dircproxy -> 57000`, `fido -> 60179`, `tfido -> 60177`) and encodes `Flgs` via `LabelEncoder` (`["M", "M *", "M d", "MR", "e", "e s", "eR"]`).
4. **Canonical Feature Set (31 features, `dataset/processed/feature_names.json`):**
   * **23 Network Flow Features:** `Flgs`, `Sport`, `SrcBytes`, `DstBytes`, `SrcLoad`, `DstLoad`, `SIntPkt`, `DIntPkt`, `SIntPktAct`, `SrcJitter`, `DstJitter`, `sMaxPktSz`, `dMaxPktSz`, `sMinPktSz`, `Dur`, `TotPkts`, `TotBytes`, `Load`, `Loss`, `pLoss`, `pSrcLoss`, `pDstLoss`, `Rate`.
   * **8 Physiological Biometric Features:** `Temp`, `SpO2`, `Pulse_Rate`, `SYS`, `DIA`, `Heart_rate`, `Resp_Rate`, `ST`.
5. **Leak-Free Scaling & Strict Runtime Mode Separation:** `StandardScaler` is fit **only** on `X_train` (`13,054` rows) and saved to `models/baseline/preprocessor.joblib`. Online inference requires callers to declare either `raw_wustl` (applies cleaning + `Flgs` encoding + scaling) or `prescaled_processed` (validates finite floats in canonical order without double-scaling). Missing or unrecognized columns are rejected rather than zero-padded.

---

## 7. Centralized LightGBM Baseline (Phase 3)

* **Trainer (`local_model/trainer.py`):** Splits `dataset/processed/train.csv` into `10,443` train and `2,611` validation samples (80/20 stratified, `random_state=42`). Trains a binary LightGBM classifier (`class_weight="balanced"`, `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `early_stopping_rounds=25`, `best_iteration=299`, training time `4.3651s` per `results/metrics/training_metadata.json`).
* **Saved Artifact:** `models/baseline/lightgbm_baseline.joblib`.
* **Evaluator (`local_model/evaluator.py`):** Evaluates strictly on `dataset/processed/test.csv` (`N=3,264`), outputting `results/metrics/baseline_evaluation.json` with binary metrics, confusion matrix, latency, top-10 feature gain importance, `roc_auc`, and `pr_auc` (computed via `sklearn.metrics.average_precision_score`).

---

## 8. Flower Federated-Learning Workflow (Phase 4)

Unlike neural networks, decision-tree split thresholds cannot be naively coordinate-averaged via FedAvg. Instead, `federated_learning/` uses a custom **Federated Soft-Voting Ensemble** built on Flower (`flwr`):

1. **Client Partitioning (`federated_learning/partitioner.py`, `train.csv` only, `random_state=42`):**
   * **IID (`client_partitions_iid.json`):** `3` balanced partitions (`Client 0`: `4,352`, `Client 1`: `4,351`, `Client 2`: `4,351`) with uniform ~12.4–12.7% attack ratios.
   * **Non-IID (`client_partitions_non_iid.json`):** `3` heterogeneous silos:
     * `Client 0` (`4,637` rows): **Data Alteration** heavy (`553` Data Alteration, `89` Spoofing, `3,995` normal).
     * `Client 1` (`4,745` rows): **Spoofing** heavy (`675` Spoofing, `74` Data Alteration, `3,996` normal).
     * `Client 2` (`3,672` rows): Mostly benign baseline (`135` Spoofing, `111` Data Alteration, `3,426` normal).
2. **In-Process Flower Coordination (`federated_learning/server.py`, `client.py`, `strategy.py`):**
   * Uses `MockClientProxy` and `IoMTFlowerClient` (`fl.client.NumPyClient`) inside a single Python process.
   * Each client fits a local LightGBM model (`150` trees, `learning_rate=0.05`, `num_leaves=31`) exclusively on its local partition and transmits its serialized booster string (`model_to_string()`) and `num_examples` to `FedSoftVotingStrategy`.
   * Aggregation occurs in **1 server round (`server_round = 1`)** by computing sample-count weights $w_i = n_i / \sum_j n_j$ and saving `client_{0,1,2}_booster.txt` and `ensemble_meta.json` under `models/federated/{iid,non_iid}/`.
   * At inference time, predicted attack probability is $P(\text{Attack} \mid x) = \sum_{i=0}^{2} w_i P_i(\text{Attack} \mid x)$ with decision threshold `0.50`.

---

## 9. Differential-Privacy Implementation & Limitations (Phase 5)

Modules in `privacy/` (`clipping.py`, `differential_privacy.py`, `conditional_accountant.py`, `privacy_evaluator.py`) investigate post-hoc perturbation of trained LightGBM booster leaf values:
* **Mechanism:** Clips leaf values to $[-C_{\text{leaf}}, +C_{\text{leaf}}]$ with $C_{\text{leaf}} = 2.0$, computes a fixed-topology $L_2$ leaf-vector sensitivity $\Delta_2 = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ ($L_{\text{total}} = 4650 \implies \Delta_2 \approx 272.76$), solves for noise scale $\sigma^*$ using the Balle & Wang (ICML 2018) Analytical Gaussian Mechanism (`scipy.optimize.brentq`), and generates deterministic per-seed noise via `numpy.random.SeedSequence` (CRN).
* **Critical Limitations & Discontinuation (`results/metrics/privacy_utility_tradeoff.json`):**
  1. **No End-to-End DP Guarantee:** Because LightGBM tree split features and thresholds are learned directly from sensitive data, perturbing only leaf outputs while releasing exact tree structure **does not provide record-level, model-level, or patient-level Differential Privacy**. `epsilon` acts strictly as a nominal fixed-topology calibration knob.
  2. **Severe Utility Collapse (Stage 1b):** On IID Client 0 at nominal `epsilon = 50.0` (`delta = 1e-5`, $\sigma^* = 40.85$, 5 seeds `42..46`), mean Accuracy dropped from `94.55%` to `50.29%`, mean Attack F1 collapsed from `78.35%` to `12.46%`, and mean ROC-AUC fell from `0.9620` to `0.3328` (`results/metrics/stage1b_feasibility_results.json`).
  3. **Option C Outcome:** Further Tier 3 sweeps (`epsilon in {1.0, 5.0, 10.0}`) were formally discontinued. Phase 5 artifacts in `models/privacy/` are strictly offline research archives and are excluded from the serving API.

---

## 15. Evaluation Results (Verified Archived Metrics)

All metrics below are taken directly from `results/metrics/` on the **held-out stratified test split** (`dataset/processed/test.csv`, $N = 3,264$: `2,855` Normal, `409` Combined Attack), except the session-group robustness ablation.

### A. Centralized Baseline vs. Federated Ensembles (`baseline_evaluation.json`, `federated_evaluation.json`)

| Model | Accuracy | Attack Precision | Attack Recall | Attack F1 | Macro F1 | ROC-AUC | FPR | FNR | Comm. (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Centralized Baseline (Phase 3)** | `97.15%` | `87.26%` | `90.46%` | `88.84%` | `93.60%` | `0.9881` | `1.89%` | `9.54%` | `0.0` |
| **Federated IID Ensemble (Phase 4)** | `95.68%` | `85.45%` | `78.97%` | `82.08%` | `89.81%` | `0.9746` | `1.93%` | `21.03%` | `1,527.58` |
| **Federated Non-IID Ensemble (Phase 4)** | `94.82%` | `92.86%` | `63.57%` | `75.47%` | `86.29%` | `0.9762` | `0.70%` | `36.43%` | `1,527.13` |

* **Baseline PR-AUC (`average_precision_score`):** `0.9577` (`0.957741` in `baseline_evaluation.json`; per-model PR-AUC for IID/Non-IID is not exported in `federated_evaluation.json`).
* **Confusion Matrices ($N=3,264$):**
  * **Centralized Baseline:** `TN = 2,801`, `FP = 54`, `FN = 39`, `TP = 370`
  * **Federated IID Ensemble:** `TN = 2,800`, `FP = 55`, `FN = 86`, `TP = 323`
  * **Federated Non-IID Ensemble:** `TN = 2,835`, `FP = 20`, `FN = 149`, `TP = 260`

### B. Feature & Split Ablation Experiments (`comparative_experiments.json`)

| Experiment Variant | Features | Accuracy | Precision | Recall | Attack F1 | ROC-AUC |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Unscaled (All 31 Features)** | `31` | `97.30%` | `88.12%` | `90.71%` | `89.40%` | `0.9886` |
| **Scaled / Network + Biometric** | `31` | `96.94%` | `86.01%` | `90.22%` | `88.07%` | `0.9877` |
| **Network-Only** | `23` | `90.41%` | `59.41%` | `74.08%` | `65.94%` | `0.9339` |
| **Session-Group Split (Robustness)** | `31` | `83.90%` | `13.87%` | `32.87%` | `19.51%` | `0.5812` |

* **Key Takeaway on Evaluation Methodology:** Adding the 8 physiological vitals lifts Attack F1 from `65.94%` to `88.07%` (+22.13 pts). However, under a strict **Session-Group Split**, Attack F1 drops sharply to `19.51%` (`FP=441`, `FN=145`), indicating that random row-level stratification overestimates generalization across completely unseen monitoring sessions or devices.

### C. Phase 5 Experimental Privacy Feasibility (`stage1b_feasibility_results.json`)

| Condition (`IID Client 0`, $N=3,264$) | Accuracy | Attack F1 | ROC-AUC | Privacy Status |
| --- | ---: | ---: | ---: | --- |
| **Unperturbed Reference (`Client 0`)** | `94.55%` | `78.35%` | `0.9620` | None (`tier1_untouched`) |
| **Nominal $\epsilon=50.0, \delta=10^{-5}, C_{\text{leaf}}=2.0$ (5 seeds mean)** | `50.29%` (95% CI `[37.27%, 63.31%]`) | `12.46%` (95% CI `[5.14%, 19.77%]`) | `0.3328` (95% CI `[0.1966, 0.4690]`) | Nominal fixed-topology calibration only (No formal DP guarantee) |

---

