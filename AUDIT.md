# IoMT Intrusion Detection System — Step 0 Repository Audit

**Date:** 2026-12-18  
**Branch / Base Commit:** `vaishnavi` @ `9231412` (`feat: add JWT RBAC and enterprise SOC dashboard`)  
**Scope:** Read-only code, dataset, artifact, and environment audit against target abstract claims prior to Step 1 implementation.

---

## 1. Current Dataset Loading & On-Disk Inventory

Dataset discovery currently lives in `data_processing/loader.py` (`DataLoader`), which handles only raw `WUSTL-EHMS-2020` CSV discovery (`get_wustl_filepath()`, `load_wustl_raw()`) and exposes an unused path stub `get_ciciomt_dir()` pointing to `dataset/raw/CICIoMT2024`. No common multi-dataset loader interface (`load()`, feature list, binary/multi-class targets, group/session IDs) exists yet, and there is no loader for `ECU-IoHT` or `CICIoMT2024`.

### Verified On-Disk Datasets (`dataset/`)

| Dataset | Location on Disk | Status | Verified Structure & Observations |
| --- | --- | --- | --- |
| **WUSTL-EHMS-2020** | `dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv` and `dataset/processed/{train.csv, test.csv, feature_names.json}` | **Complete** | `16,318` rows, `45` raw columns, `0` missing values, `0` exact duplicate rows (`dataset_inspection_summary.json`). Classes: `normal` (`14,272`), `Spoofing` (`1,124`), `Data Alteration` (`922`). Binary split (`Label`): `14,272` (`0`) vs `2,046` (`1`). Processed stratified 80/20 split: `13,054` train / `3,264` test (`2,855` Normal, `409` Attack). |
| **ECU-IoHT** | `dataset/raw/ECU_IoHT/ECU_IoHT.xlsx` | **Present on disk (unintegrated)** | Single worksheet `'ECU-IoHT'`, `111,207` data rows across `9` columns (`['No.', 'Time', 'Source', 'Destination', 'Protocol', 'Length', 'Info', 'Type', 'Type of attack']`). `Type`: `Attack` (`87,754`), `Normal` (`23,453`). `Type of attack`: `Smurf Attack` (`77,920`), `No Attack` (`23,453`), `Nmap Port Scan` (`6,836`), `ARP Spoofing` (`2,359`), `DoS Attack` (`639`). Note: reading `.xlsx` via Pandas requires `openpyxl` (`MISSING` in `.venv`). |
| **CICIoMT2024** | `dataset/raw/CICIoMT2024/wifi and mqtt/` | **Partial (`Bluetooth/` Missing)** | `wifi and mqtt/attacks/csv/` contains `51` train CSVs (`7,160,831` rows) and `21` test CSVs (`1,614,182` rows) across `45` flow features (`Header_Length` .. `Weight`), with labels in filenames (`ARP_Spoofing`, `Benign`, `MQTT-DDoS-*`, `MQTT-DoS-*`, `MQTT-Malformed_Data`, `Recon-*`, `TCP_IP-DDoS-*`, `TCP_IP-DoS-*`). **The `Bluetooth` subset documented in `dataset/raw/CICIoMT2024/README.pdf` is missing from `dataset/raw/CICIoMT2024/`.** |

---

## 2. Current Preprocessing Pipeline

1. **Cleaning (`data_processing/cleaner.py`, `DataCleaner.clean`):**
   - Strips leading/trailing whitespace on `object` columns.
   - Maps `Sport` string port names (`dircproxy -> 57000`, `fido -> 60179`, `tfido -> 60177`), parses ints cleanly.
   - Drops `5` identifier/sequence leakage columns (`SrcAddr`, `DstAddr`, `SrcMac`, `DstMac`, `Packet_num`).
   - Drops `7` WUSTL zero-variance columns (`Dir`, `Dport`, `SrcGap`, `DstGap`, `DIntPktAct`, `dMinPktSz`, `Trans`), leaving **31 features** (`23` network flow + `8` physiological biometric) plus target columns (`Label`, `Attack Category`).
2. **Offline Split & Scaling (`data_processing/preprocess.py`, `Preprocessor.run_pipeline`):**
   - Maps `Attack Category` (`normal: 0`, `Spoofing: 1`, `Data Alteration: 2`), fits `LabelEncoder` on `Flgs` (note: called before `train_test_split` on line 67), and performs an 80/20 row-level `train_test_split(..., stratify=y_multi, random_state=42)`.
   - Fits `StandardScaler` on `X_train` (`13,054` rows) only, transforms `X_train` and `X_test`, exports `dataset/processed/{train.csv, test.csv, feature_names.json}`, and saves `models/baseline/preprocessor.joblib` (`2.81 KB`).
3. **Ablation & Session-Group Generalization (`local_model/experiments.py`, `BaselineExperiments.run_all`):**
   - Evaluates unscaled vs. scaled 31 features, Network-only (`23` features), Network+Biometric (`31` features), and a contiguous temporal block **Session-Group Split** (`Block_ID` holding out 20% of contiguous attack/normal bursts).
4. **Online Serving Preprocessing (`backend/services/preprocessing_service.py`, `PreprocessingService`):**
   - Strictly separates `raw_wustl` (validates exact `31` features, rejects unknown `Flgs` or invalid `Sport`, scales once) and `prescaled_processed` (validates `31` finite floats without double-scaling). Hardcoded to `31` WUSTL features only (`len(self.feature_columns) != 31` check on line 68).

---

## 3. Current Federated Strategy & Simulation Architecture

Implemented in `federated_learning/`:
- **Partitioning (`federated_learning/partitioner.py`, `IoMTDataPartitioner`):**
  - Splits `dataset/processed/train.csv` (`13,054` rows) across `3` simulated clients:
    - `partition_iid`: uniform random split (`4,352` / `4,351` / `4,351`, attack ratios `12.71%` / `12.39%` / `12.53%`).
    - `partition_non_iid`: manually coded class-skew split (`Client 0`: `4,637` rows Data-Alteration-heavy `553/89`; `Client 1`: `4,745` rows Spoofing-heavy `675/74`; `Client 2`: `3,672` rows mostly normal `135/111`), **not** Dirichlet ($\alpha=0.5$).
- **Client Training (`federated_learning/client.py`, `IoMTFlowerClient`):**
  - Subclasses `flwr.client.NumPyClient`. On `fit()`, each client trains a standalone `lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, class_weight="balanced")` strictly on its local partition and transmits the entire plaintext LightGBM model text (`clf.booster_.model_to_string()`) as `uint8` bytes alongside `num_examples`.
- **Server Orchestration & Strategy (`federated_learning/server.py`, `strategy.py`, `ensemble.py`):**
  - Uses `MockClientProxy(fl.server.client_proxy.ClientProxy)` in-process (no networked Flower SuperLink/gRPC nodes).
  - **`FedSoftVotingStrategy` runs strictly `server_round = 1`** (`aggregate_fit`), reconstructs each client's `lgb.Booster`, saves `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt` and `ensemble_meta.json`, and computes global probabilities via sample-weighted soft voting: $P(y=1\mid x) = \sum_k \frac{n_k}{N} P_k(y=1\mid x)$ (`FederatedEnsembleEvaluator`).
  - **Key Gaps:** No iterative histogram gradient aggregation across rounds, no Secure Aggregation (`flwr 1.30.0` installed has no `secagg` workflow module), and no Differential Privacy inside federated training.

---

## 4. Saved Model & Evaluation Artifacts

### Model Artifacts (`models/`)
- `models/baseline/lightgbm_baseline.joblib` (`1,039.65 KB`), `preprocessor.joblib` (`2.81 KB`)
- `models/federated/iid/`: `client_0_booster.txt` (`509.75 KB`), `client_1_booster.txt` (`508.84 KB`), `client_2_booster.txt` (`508.99 KB`), `ensemble_meta.json` (`0.29 KB`)
- `models/federated/non_iid/`: `client_0_booster.txt` (`510.51 KB`), `client_1_booster.txt` (`508.35 KB`), `client_2_booster.txt` (`508.28 KB`), `ensemble_meta.json` (`0.29 KB`)
- `models/privacy/`: offline Stage 1a/1b (`client_0_eps50.0_seed42..46.txt`, ~`500.3 KB`) and Tier 2 (`epsinf_deterministic.txt`), excluded from backend serving.

### Saved Metric Reports (`results/metrics/`)
- **Centralized Baseline (`results/metrics/baseline_evaluation.json`, `training_metadata.json`, `WUSTL` test `N=3,264`):**
  - Training: `4.3651s`, `best_iteration=299`, `10,443` train / `2,611` val (`random_state=42`).
  - Accuracy: `97.15%` (`0.971507`), Precision: `87.26%`, Recall: `90.46%`, Attack F1: `88.84%`, Macro F1: `93.60%`, ROC-AUC: `0.9881`, PR-AUC: `0.9577`, FPR: `1.89%`, FNR: `9.54%`, Latency: `0.00491 ms/sample`, Confusion Matrix: `TN=2,801, FP=54, FN=39, TP=370`.
- **Federated Soft-Voting (`results/metrics/federated_evaluation.json`, `WUSTL` test `N=3,264`, `server_round=1`):**
  - **IID Ensemble:** Accuracy `95.68%`, Precision `85.45%`, Recall `78.97%`, Attack F1 `82.08%`, Macro F1 `89.81%`, ROC-AUC `0.9746`, FPR `1.93%`, FNR `21.03%`, Latency `0.02611 ms/sample`, Comm `1,527.58 KB`, CM: `TN=2,800, FP=55, FN=86, TP=323`.
  - **Non-IID Ensemble:** Accuracy `94.82%`, Precision `92.86%`, Recall `63.57%`, Attack F1 `75.47%`, Macro F1 `86.29%`, ROC-AUC `0.9762`, FPR `0.70%`, FNR `36.43%`, Latency `0.02609 ms/sample`, Comm `1,527.13 KB`, CM: `TN=2,835, FP=20, FN=149, TP=260`.
- **Comparative Experiments (`results/metrics/comparative_experiments.json`):**
  - Scaled (`31` feat): Acc `96.94%`, Attack F1 `88.07%`, ROC-AUC `0.9877`.
  - Unscaled (`31` feat): Acc `97.30%`, Attack F1 `89.40%`, ROC-AUC `0.9886`.
  - Network-Only (`23` feat): Acc `90.41%`, Attack F1 `65.94%`, ROC-AUC `0.9339`.
  - **Session-Group Split (`31` feat):** Acc `83.90%`, Prec `13.87%`, Rec `32.87%`, Attack F1 `19.51%`, ROC-AUC `0.5812` (`FP=441, FN=145`), demonstrating severe performance drop when contiguous capture sessions are held out vs. row-level stratified splitting.
- **Discontinued Post-Hoc Privacy (`results/metrics/stage1b_feasibility_results.json`, `privacy_utility_tradeoff.json`, `privacy/`):**
  - Stage 1b perturbed raw leaf values (`C_leaf=2.0`, `Delta_2=272.76`, nominal `epsilon=50.0`, `delta=1e-5`, `sigma*=40.85`) over 5 seeds (`42..46`) on IID Client 0: mean Accuracy collapsed from `94.55%` to `50.29%` (`95% CI [37.27%, 63.31%]`), mean Attack F1 fell from `78.35%` to `12.46%` (`95% CI [5.14%, 19.77%]`), mean ROC-AUC fell from `0.9620` to `0.3328` (`95% CI [0.1966, 0.4690]`). Does **not** provide end-to-end DP because tree splits depend on unperturbed data (`privacy/conditional_accountant.py` explicitly disclaims DP; Option C halted Tier 3 sweeps).

---

## 5. Backend, Dashboard & Environment Observations

- **FastAPI Backend (`backend/main.py`, `backend/routes/`, `backend/services/`):**
  - Serves `centralized_baseline`, `federated_iid`, `federated_non_iid` on WUSTL `31` features (`backend/services/model_service.py`), binary (`0/1`) predictions only (`backend/schemas/prediction.py`).
  - Secured with OAuth2 Password (`POST /auth/token` + `OAuth2PasswordBearer`) and JSON `POST /auth/login` (`HS256` PyJWT + `bcrypt`) and server-side RBAC (`admin`, `analyst`, `viewer`).
  - **Replay Observation (`backend/services/replay_service.py` & `frontend/src/pages/ReplayPage.tsx`):** `ReplayPage.tsx` polls every `1000ms` while `batch_size=25, interval_ms=250, max_records=50` completes in ~250ms, fetches a hardcoded `limit=50` on `/replay/events` and `/replay/alerts` (`getReplayEvents(50)`, `getReplayAlerts(50)`), and the first 30–50 rows of `dataset/processed/test.csv` only contain 1–2 attack samples (`Label == 1` count in first 50 rows = `2`). Small batch streaming & live UI limit scaling need alignment in Step 5.
- **Missing Python Packages in `.venv` (`Python 3.10.10`):** `xgboost`, `openpyxl` (required for `ECU_IoHT.xlsx`), `opacus` / `dp-accounting`, `pytest`.
- **Missing CLI / Runtime Tools on Windows Host:** `docker` (absent), `wsl` (not installed), `make` / `mingw32-make` (absent). Linux container/cgroup memory limits requested in Step 4 cannot run natively via Docker on this machine unless Docker/WSL is installed.

---

## 6. Abstract Claims Gap Matrix

| # | Abstract Claim | Status | Supporting Evidence in Code/Artifacts | Critical Gaps |
| --- | --- | --- | --- | --- |
| **1** | Ultra-lightweight LightGBM local models trained on edge nodes with Flower (`flwr`) | **PARTIAL** | `federated_learning/{client.py, server.py, strategy.py}` (`flwr==1.30.0`, `lightgbm==4.7.0`, client boosters ~`508–511 KB`). | Executed in-process (`MockClientProxy`) on unrestricted desktop CPU/RAM; zero resource-constrained edge profiling (`benchmarks/edge_profile.py` missing; Docker/WSL absent on host). |
| **2** | Clients share only model updates, protected by Secure Aggregation and Differential Privacy | **MISSING** | Offline `privacy/` module tests post-hoc leaf clamping/noise on Stage 1b (`12.46%` Attack F1) and explicitly disclaims DP (`privacy/conditional_accountant.py`, `privacy_utility_tradeoff.json`). | `FedSoftVotingStrategy` sends full plaintext tree strings in 1 round; **no** federated histogram aggregation, **no** Secure Aggregation, **no** DP split/histogram privacy, **no** RDP/moments accountant (`opacus`/`dp-accounting` missing), and `Privacy` page absent. |
| **3** | Primary evaluation on WUSTL-EHMS-2020. Cross-domain validation on ECU-IoHT and CICIoMT2024 | **PARTIAL** | WUSTL-EHMS-2020 centralized & FL evaluation complete (`baseline_evaluation.json`, `federated_evaluation.json`); `ECU_IoHT.xlsx` and `CICIoMT2024/wifi and mqtt/` CSVs are on disk. | No `data/loaders/*`, `data/LABEL_MAP.md`, or multi-dataset pipelines; `ECU-IoHT` & `CICIoMT2024` untested; **`CICIoMT2024` Bluetooth subset is missing on disk**; API/UI locked to WUSTL `31` features. |
| **4** | LightGBM + Flower lowers memory overhead and execution latency vs. standard tree-based models | **PARTIAL** | LightGBM baseline/ensemble size (`1039.65 KB` / `~509 KB`), latency (`0.00491 ms/sample`), and comm (`1527 KB`) recorded. | No comparative efficiency benchmark (`benchmarks/model_efficiency.py` missing); no XGBoost (`xgboost` missing), RandomForest, ExtraTrees, or DecisionTree measurements; no peak training RAM profiling; no `/metrics/efficiency` endpoint or Overview chart/table. |
| **5** | Classifies DDoS, Data Injection and MitM-type attacks (mapped to each dataset's real labels) | **MISSING** | `data_processing/preprocess.py` defines `ATTACK_LABEL_MAP` (`0: normal, 1: Spoofing, 2: Data Alteration`); WUSTL lacks DDoS. | All trained/evaluated/served models (`local_model/trainer.py`, `federated_learning/`, `backend/`) are strictly binary (`0/1`); zero multi-class training, zero label mapping doc (`data/LABEL_MAP.md`), and zero DDoS/MitM evaluation on ECU-IoHT or CICIoMT2024. |
