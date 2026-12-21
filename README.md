# Privacy-Aware Federated Intrusion Detection for Internet of Medical Things (IoMT)

**Final-Year B.Tech Computer Science Project** — A unified machine-learning, federated-learning simulation, backend inference API, and Security Operations Center (SOC) web dashboard for detecting cyber-physical intrusions across IoMT network and patient biometric telemetry using **WUSTL-EHMS-2020**, **LightGBM**, **Flower**, **FastAPI**, and **React + TypeScript**.

> [!IMPORTANT]
> **Scope, Academic Honesty & Research Disclaimer**
> - **Flower Federated Simulation:** Federated training runs as an **in-process single-machine simulation** (`MockClientProxy` and `IoMTFlowerClient` in `federated_learning/server.py`) with single-round (`server_round = 1`) soft-voting ensemble aggregation, **not** a distributed multi-device networked deployment.
> - **Experimental Differential Privacy Only:** Modules under `privacy/` implement preliminary leaf-value clipping and fixed-topology Analytical Gaussian noise experiments (`Phase 5`). Because tree split structures depend on training data, nominal `epsilon` values **do not establish a formal end-to-end Differential Privacy guarantee**. Tier 3 noisy sweeps were discontinued under Option C, and Phase 5 experimental models are **excluded** from the served backend and dashboard.
> - **Simulated Traffic Replay:** The dashboard replay engine streams recorded WUSTL-EHMS-2020 CSV datasets incrementally using application-clock timestamps—**not** live hospital packet capture or connected medical-device traffic. Host metrics measure the local machine running FastAPI (`psutil`), **not** patient sensors.
> - **Research Prototype Only:** This project is **not clinically validated** and is **not production-ready** for live hospital networks without external TLS/HTTPS termination, reverse-proxy rate limiting, production secret/user provisioning (`IOMT_ENV=production`, `IOMT_JWT_SECRET`, `IOMT_USERS_JSON`), and signed model manifests.

---

## 1. Project Objective

The objective of this project is to design, evaluate, and demonstrate a unified Intrusion Detection System (IDS) for Internet of Medical Things (IoMT) environments that:
1. Combines **network-flow features** and **patient physiological vitals** from the WUSTL-EHMS-2020 testbed to detect **Spoofing** and **Data Alteration** attacks.
2. Compares a **centralized LightGBM baseline** against **Federated IID** and **Federated Non-IID** LightGBM ensembles coordinated via Flower without sharing raw client training rows.
3. Empirically tests post-hoc **leaf clipping and Analytical Gaussian noise perturbation** and documents the resulting privacy–utility trade-off transparently.
4. Exposes verified Phase 3 and Phase 4 models through a hardened **FastAPI inference/replay service** and an accessible **React SOC dashboard**.

---

## 2. Problem Statement & Motivation

Healthcare IoMT networks integrate wearable sensors, infusion monitors, and bedside gateways connected over wireless and wired hospital networks. These environments face two practical challenges:
- **Multi-domain Attacks:** Attackers can impersonate devices (**Spoofing**) or tamper with patient readings in transit (**Data Alteration**). Relying on network flow statistics alone misses subtle biometric manipulations; combining network and physiological features significantly improves attack F1-score (`65.94%` network-only vs. `88.07%` combined in `results/metrics/comparative_experiments.json`).
- **Privacy & Data Silos:** Hospital departments or clinics generate heterogeneous (**Non-IID**) attack profiles and cannot freely centralize sensitive patient telemetry. While federated soft-voting ensembles allow local tree models to collaborate without raw data pooling, naive post-hoc Differential Privacy on gradient-boosted trees causes steep utility collapse. Demonstrating both what works and where privacy mechanisms break down is critical for honest medical cybersecurity engineering.

---

## 3. Technologies & Languages

| Layer | Technologies Used |
| --- | --- |
| **Languages** | Python (`3.10.10` verified in `.venv`), TypeScript (`5.x`), CSS3, HTML5 |
| **Machine Learning** | LightGBM (`>=4.3.0`), scikit-learn (`>=1.3.2`), pandas (`>=2.1.0`), NumPy (`>=1.24.0,<2.0.0`), joblib (`>=1.3.2`) |
| **Federated Learning** | Flower (`flwr>=1.8.0`) with custom `FedSoftVotingStrategy` |
| **Privacy Analysis** | SciPy (`brentq`, `norm` Analytical Gaussian solver), `numpy.random.SeedSequence` (Common Random Numbers) |
| **Backend API** | FastAPI (`>=0.110.0`), Uvicorn (`>=0.28.0`), Pydantic (`>=2.6.0`), PyJWT (`>=2.8.0`), bcrypt (`>=4.1.0`), psutil (`>=5.9.8`), requests (`>=2.31.0`) |
| **Frontend Dashboard** | React (`18.3.1`), Vite (`8.4.1`), Vitest (`5.1.2`), Testing Library (`@testing-library/react`), Lucide Icons (`lucide-react`) |

---

## 4. System Architecture & Workflow

```mermaid
flowchart LR
    A["Raw WUSTL-EHMS-2020 CSV<br/>(16,318 rows, 45 cols)"] --> B["data_processing/<br/>Clean & 80/20 Split<br/>(31 features, train/test CSV)"]
    B --> C["Phase 3: Centralized<br/>LightGBM Baseline"]
    B --> D["Phase 4: Flower Simulation<br/>3 Clients (IID & Non-IID)<br/>FedSoftVotingStrategy (Round 1)"]
    D -. Experimental Analysis Only .-> E["Phase 5: privacy/<br/>Clipping + CRN Gaussian<br/>(Excluded from Serving)"]
    C --> F["models/baseline/*.joblib"]
    D --> G["models/federated/{iid,non_iid}/<br/>client_{0,1,2}_booster.txt"]
    F --> H["FastAPI Backend (backend/main.py)<br/>UnifiedModelService + InferenceCoordinator<br/>+ ReplayService + MetricsService"]
    G --> H
    H <-- HTTP/JSON (127.0.0.1:8000) --> I["React SOC Dashboard (frontend/)<br/>Overview | Replay | Prediction Lab | System"]
```

### Repository Structure
* `data_processing/` — Dataset loader, cleaner (leakage/zero-variance stripping & port alias parsing), inspector, and leak-free preprocessing pipeline.
* `local_model/` — Phase 3 centralized LightGBM trainer, held-out test evaluator, predictor, and ablation experiment runner.
* `federated_learning/` — Phase 4 IID/Non-IID partitioner, `IoMTFlowerClient`, `FedSoftVotingStrategy`, `FederatedServerManager` (with `MockClientProxy`), and ensemble evaluator.
* `privacy/` — Phase 5 leaf-value clipping, Balle & Wang Analytical Gaussian solver + CRN perturbation, and conditional privacy accountant.
* `backend/` — FastAPI app factory, PyJWT (`HS256`) + bcrypt RBAC service (`services/auth.py`, `routes/auth.py`, `schemas/auth.py`), Pydantic v2 schemas, operational routes (`health`, `models`, `metrics`, `monitoring`, `predictions`, `replay`), cached model/preprocessing services, thread-safe `InferenceCoordinator`, incremental CSV `ReplayService`, and `security_utils.py`.
* `frontend/` — Vite + React + TypeScript Clinical Precision SOC dashboard (`frontend/src/styles/tokens.css`, `RouterContext`, `AuthContext`) with custom SVG visualizations (`GroupedBarChart`, `DonutChart`, `ConfusionMatrixHeatmap`, `MetricComparisonChart`, `LineChart`).
* `dataset/` — Raw WUSTL-EHMS-2020 CSV (plus an exploratory `CICIoMT2024/` folder unused by the pipeline) and processed `train.csv`, `test.csv`, and `feature_names.json`.
* `models/` — Pre-trained Phase 3 `.joblib` artifacts, Phase 4 IID/Non-IID LightGBM booster text files + `ensemble_meta.json`, and Phase 5 experimental `.txt` artifacts.
* `results/metrics/` — Archived JSON evaluation reports and partition metadata.
* `notebooks/` — Exploratory analysis and baseline notebooks (`01_dataset_analysis.ipynb`, `02_preprocessing.ipynb`, `03_baseline_model.ipynb`).
* `tests/` — Verification suites for model parity, live FastAPI HTTP endpoints, replay concurrency, federated math/isolation, Phase 5 DP schema/guardrails, and HTTP security hardening.
* `evaluation/` and `monitoring/` — Package namespace placeholders (`__init__.py` only); runtime evaluation and monitoring logic live in `local_model/`, `federated_learning/`, `privacy/`, and `backend/services/`.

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

## 10. FastAPI Backend (`backend/`)

Configured via `create_app()` in `backend/main.py` using cached startup singletons (`AuthService`, `UnifiedModelService`, `PreprocessingService`, `InferenceCoordinator`, `ReplayService`, `MetricsService`, `SystemService`):

| Method | Endpoint | Required Role | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Returns startup health, loaded model IDs (`centralized_baseline`, `federated_iid`, `federated_non_iid`), uptime, or HTTP `503` with path-redacted startup error details. |
| `GET` | `/auth/mode` | Public | Reports active environment (`development` / `production`) and whether local development demo credentials are enabled (never exposes secrets). |
| `POST` | `/auth/token` | Public | OAuth2 Password token endpoint (`application/x-www-form-urlencoded`, treating `username` as the user's email address) used by Swagger UI Authorize to auto-issue and attach `HS256` Bearer JWTs. |
| `POST` | `/auth/login` | Public | Verifies JSON email and password against salted bcrypt digests (`AuthService`) and returns a signed `HS256` Bearer JWT (`expires_in` seconds) plus user profile. |
| `GET` | `/auth/me` | `admin`, `analyst`, `viewer` | Validates the OAuth2 Bearer JWT and returns the authenticated user's `email`, `name`, and `role`. |
| `GET` | `/models` | `admin`, `analyst`, `viewer` | Lists available authoritative Phase 3/4 models, normalized weights, `decision_threshold`, `max_batch_size` (`500`), 31 feature names, and relative `artifact_paths`. |
| `GET` | `/metrics/overview` | `admin`, `analyst`, `viewer` | Read-only consolidated metrics across `baseline_evaluation.json`, `federated_evaluation.json`, `comparative_experiments.json`, Stage 1b, and Option C summaries. |
| `POST` | `/predict` | `admin`, `analyst` | Single-record binary prediction (`raw_wustl` or `prescaled_processed`), returning label, `attack_probability`, latency, and per-client probabilities (for federated models). |
| `POST` | `/predict/batch` | `admin`, `analyst` | Bounded batch prediction (`1–500` records per request). |
| `GET` | `/replay/status` | `admin`, `analyst`, `viewer` | Returns replay lifecycle state (`stopped`, `running`, `stopping`, `completed`, `error`), operational counters, and post-hoc evaluation summary. |
| `GET` | `/replay/events` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 500`) scored prediction events. |
| `GET` | `/replay/alerts` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 200`) model-predicted attack alerts (`high` / `medium`), strictly independent of CSV ground-truth labels. |
| `POST` | `/replay/start` | `admin` only | Starts incremental chunked CSV replay (`wustl_processed_test` or `wustl_raw`, `batch_size` `1–100`, `interval_ms` `0–10000`, optional `max_records`). Returns `409` on conflict. |
| `POST` | `/replay/stop` | `admin` only | Signals deterministic worker shutdown cleanly. |
| `GET` | `/monitoring/system` | `admin` only | Host-machine CPU %, RAM %, and backend uptime via `psutil` (`measurement_scope: host_application_machine_only_not_iomt_medical_device`). |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Public (dev) | Interactive OpenAPI schema/UI with OAuth2 Password (`OAuth2PasswordBearer`) Authorize support via email/password (disabled when `IOMT_DISABLE_DOCS=1`). |

**Authentication, RBAC & Baseline Hardening:**
* `AuthService` (`backend/services/auth.py`) enforces `PyJWT` (`HS256` explicit algorithm whitelist + required `sub`, `role`, `iat`, `exp` claims), `OAuth2PasswordBearer(tokenUrl="/auth/token")` (`Authorization: Bearer` extraction and OpenAPI integration), and salted `bcrypt` password verification (`verify_password` equalizes work on unknown emails). Never serves plaintext passwords or hashes.
* Local dev demo accounts (`admin`, `analyst`, `viewer`) are automatically disabled when `IOMT_ENV=production`, `IOMT_ENABLE_DEMO_AUTH=false`, or `IOMT_USERS_JSON` is provided; production mode fails closed (`AuthConfigurationError` -> `503`) if a 32+ char `IOMT_JWT_SECRET` or `IOMT_USERS_JSON` is missing.
* `InferenceCoordinator` serializes model calls via `BoundedSemaphore(1)` + ordered per-model locks to keep background replay and interactive `/predict` calls thread-safe and deadlock-free.
* Enforces a `2 MiB` HTTP request body limit (`HTTP 413`), Pydantic caps (`extra="forbid"`, non-finite `NaN`/`Inf` rejection, `<= 64` feature keys, `<= 128` char string values), path-redacted HTTP errors (`backend/services/security_utils.py`), CORS defaults restricted to loopback Vite dev origins, and baseline response security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`).

---

## 11. React SOC Dashboard (`frontend/`)

Built with React 18, TypeScript (`strict: true`), Vite, and **Clinical Precision SOC** dark styling (`#09090B` `240px` sticky sidebar, `#0C0C0E` full-width workspace, `48px` sticky utility topbar, `1px` structured `#27272A` card grid in `frontend/src/styles/tokens.css`):
1. **Authentication & Protected RBAC Routing (`LoginPage.tsx`, `AuthContext.tsx`, `RouterContext.tsx`, `AccessDeniedPage.tsx`):** Split-screen login workspace storing JWT tokens in `sessionStorage` (`iomt_soc_access_token`), restoring sessions via `GET /auth/me`, redirecting unauthenticated visitors to `/login`, logging out on `401` token expiry, showing dev-only demo quick-fill buttons only when `/auth/mode` reports `demo_auth_enabled=true` alongside `frontend/.env.development` flags, and rendering `403 — Access Denied` when an authenticated user opens a route above their role scope.
2. **Overview (`OverviewPage.tsx`):** Backend health + Retry controls, 4-column KPI strip, sortable comparison matrices (`Centralized Baseline`, `Federated IID`, `Federated Non-IID`, ablation experiments), baseline `PR-AUC` (`0.9577`), keyboard-focusable Grouped Performance SVG bar chart & Binary Class Donut (`N=3,264`), Confusion Matrix Heatmaps, Top-10 Baseline Feature Importance bars, per-client IID/Non-IID comparison charts, and Phase 5 Option C discontinuation notes.
3. **Recorded Traffic Replay (`ReplayPage.tsx`):** Horizontal toolbar (`Admin` start/stop controls, `Analyst` disabled controls with keyboard-focusable `Requires Admin role` tooltip, `Viewer` read-only auditor badge with Start/Stop hidden), polls `/replay/{status,events,alerts}` while active, displays operational counters, Class Distribution Donut, Alert Severity breakdown, Sequential Attack Probability Line Chart, filterable/searchable Alerts & Events tables, and separated post-hoc ground-truth evaluation.
4. **Prediction Lab (`PredictPage.tsx`, `admin` & `analyst`):** Split-pane IDE workspace with 1-click authentic `WUSTL-EHMS-2020` sample loaders (`Load Sample Normal Record`, `Load Sample Attack Record` across `prescaled_processed` and `raw_wustl`), JSON formatter, client validation, single/batch (`<= 500`) inference visualizations, per-client soft-vote meters, and raw response JSON inspector.
5. **System Monitoring (`SystemPage.tsx`, `admin` only):** Polls `GET /monitoring/system` every `3000ms` to plot real session-only CPU and RAM trends (`<= 30` samples, zero fabricated history), explicitly surfacing host-machine telemetry scope and polling recovery.

---

## 12. Installation & Setup

### Verified Prerequisites
* **Python:** `3.10.10` (verified in `.venv`)
* **Node.js & npm:** `Node.js v22.22.3` and `npm 10.9.8` (verified locally)
* **OS:** Commands below show Windows PowerShell (verified) and POSIX equivalents.

### Required Data & Artifact Files (Already Included in Repository)
To run the backend and dashboard without retraining:
* `dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv`
* `dataset/processed/train.csv`, `dataset/processed/test.csv`, `dataset/processed/feature_names.json`
* `models/baseline/lightgbm_baseline.joblib`, `models/baseline/preprocessor.joblib`
* `models/federated/iid/{client_0_booster.txt, client_1_booster.txt, client_2_booster.txt, ensemble_meta.json}`
* `models/federated/non_iid/{client_0_booster.txt, client_1_booster.txt, client_2_booster.txt, ensemble_meta.json}`
* `results/metrics/{baseline_evaluation.json, federated_evaluation.json, comparative_experiments.json, stage1b_feasibility_results.json, privacy_utility_tradeoff.json}`

### Step 1: Python Virtual Environment & Dependencies
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Step 2: Frontend Dependencies
```bash
npm --prefix frontend install
```

### Optional Environment Variables (All Optional in Dev — Required Controls for Production)

| Variable | Component | Default Behavior When Unset |
| --- | --- | --- |
| `IOMT_PROJECT_ROOT` | Backend (`backend/main.py`) | Repository root directory containing `models/`, `dataset/`, `results/` |
| `IOMT_ENV` | Backend (`backend/services/auth.py`) | `development`; set `production` to disable demo auth and enforce `IOMT_JWT_SECRET` + `IOMT_USERS_JSON` |
| `IOMT_ENABLE_DEMO_AUTH` | Backend (`backend/services/auth.py`) | Auto-enabled in `development` only when `IOMT_USERS_JSON` is empty; forbidden when `IOMT_ENV=production` |
| `IOMT_JWT_SECRET` | Backend (`backend/services/auth.py`) | Ephemeral random secret in `development`; required (`>= 32` chars) in `production` |
| `IOMT_JWT_EXPIRE_SECONDS` | Backend (`backend/services/auth.py`) | `3600` seconds (1 hour) |
| `IOMT_USERS_JSON` | Backend (`backend/services/auth.py`) | JSON array of provisioned `{email, name, role, password_hash\|password}` users; required in `production` |
| `IOMT_DEMO_{ADMIN,ANALYST,VIEWER}_{EMAIL,PASSWORD}` | Backend (`backend/services/auth.py`) | Optional overrides for dev-only demo identities (`@iomt-soc.local`) |
| `IOMT_CORS_ORIGINS` | Backend (`backend/main.py`) | `http://localhost:5173,http://127.0.0.1:5173` (wildcard `*` entries are ignored) |
| `IOMT_DISABLE_DOCS` | Backend (`backend/main.py`) | Docs enabled (`false`); set `1` / `true` / `yes` to disable `/docs`, `/redoc`, `/openapi.json` |
| `VITE_API_BASE_URL` | Frontend (`frontend/src/api/client.ts`) | `http://127.0.0.1:8000` (non-`http:`/`https:` values fall back to default) |
| `VITE_DEMO_AUTH_ENABLED` / `VITE_DEMO_*` | Frontend (`frontend/.env.development`) | Dev-only quick-fill controls omitted from production `vite build` |

---

## 13. How to Run Backend & Frontend

Open **two terminals** at the repository root:

### Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`)
**Windows (PowerShell):**
```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
**Linux / macOS:**
```bash
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Start React Dashboard (`http://127.0.0.1:5173`)
```bash
npm --prefix frontend run dev
```
Then open `http://127.0.0.1:5173/` in Chrome/Edge/Firefox.

### Optional Production Frontend Build & Preview
```bash
npm --prefix frontend run build
npm --prefix frontend run preview
```

### Optional ML/FL Regeneration Commands *(Not Needed for Demo)*
Only run these if you intentionally want to regenerate processed splits or retrain/overwrite saved artifacts:
```powershell
.venv\Scripts\python.exe data_processing/preprocess.py
.venv\Scripts\python.exe local_model/trainer.py
.venv\Scripts\python.exe federated_learning/server.py
```

---

## 14. How to Run Tests

All test suites under `tests/` are standalone Python scripts (not pytest-dependent), and the frontend uses Vitest + TypeScript. Run from the repository root:

### Python Suites (Windows PowerShell; substitute `.venv/bin/python` on Linux/macOS)
```powershell
# Phase 6 Step 1: Model loading, feature ordering, no-double-scaling & Phase 3/4 parity (10/10)
.venv\Scripts\python.exe tests/test_model_service.py

# Phase 6 Step 2: Live Uvicorn HTTP endpoints, CORS, validation, batch boundaries & 503 check (17 checks)
.venv\Scripts\python.exe tests/test_backend_api.py

# Phase 6 Step 3: Replay lifecycle, ground-truth isolation, bounded buffers & concurrency (12 check groups)
.venv\Scripts\python.exe tests/test_replay_and_alerts.py

# Authentication & RBAC: PyJWT HS256 enforcement, role permission matrix & production fail-closed checks (3 suites)
.venv\Scripts\python.exe tests/test_auth_rbac.py

# Task 4 Security Hardening: Path redaction, relative /models, 413 body limit, headers, docs toggle (4 suites)
.venv\Scripts\python.exe tests/test_security_hardening.py

# Phase 4 Federated Unit Tests: Partition isolation, booster serialization fidelity & soft-voting math (7 tests)
.venv\Scripts\python.exe tests/test_federated.py

# Phase 5 DP Unit & Artifact Tests: Clipping, Analytical Gaussian solver, CRN, Option C schema/guards (15 tests)
.venv\Scripts\python.exe tests/test_privacy.py
```

### Frontend Typecheck, Tests & Production Build (`17` Vitest tests)
```powershell
Set-Location frontend
npx tsc --noEmit
npm test
npm run build
```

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

## 16. Project Limitations & Future Improvements

### Current Technical & Security Limitations
1. **Local Loopback Demo Posture (Not Production-Ready):** Although application endpoints now enforce PyJWT `HS256` Bearer authentication and server-side RBAC, default local development runs over loopback HTTP without external TLS/HTTPS termination or reverse-proxy per-IP rate limiting; clinical deployment also requires setting `IOMT_ENV=production` with a provisioned `IOMT_JWT_SECRET` and `IOMT_USERS_JSON`.
2. **Deserialization Integrity:** Phase 3 `.joblib` artifacts rely on Python `pickle` deserialization without cryptographic signature or SHA-256 verification prior to loading.
3. **In-Process Single-Round FL:** Uses `MockClientProxy` for local simulation rather than distributed Flower gRPC/TLS clients (`client -> server`), and `FedSoftVotingStrategy` relies on client-reported `num_examples` without Byzantine validation.
4. **No Formal DP or Secure Aggregation:** Post-hoc leaf noise on fixed GBDT trees collapsed model utility without providing split-structure privacy.
5. **Generalization Gap & Binary Labeling:** Runtime inference predicts binary `Normal` vs. `Attack` rather than 3-class (`Spoofing` vs. `Data Alteration`) labels, and session-group ablation shows substantially lower performance across unseen capture sessions.

### Recommended Future Improvements
1. **Production Infrastructure Hardening:** Deploy behind a TLS reverse proxy with HSTS and per-IP rate limiting, enforce SHA-256 verification (or migrate away from `.joblib` pickle artifacts), and generate a pinned `requirements.lock` after `pip-audit`/`npm audit`.
2. **Formally Differentially Private GBDTs:** Replace post-hoc leaf noise with a formally DP tree-learning algorithm (e.g., DP-GBDT with differentially private split selection) and Secure Aggregation across real networked Flower clients.
3. **Session-Aware & Cross-Dataset Validation:** Train and evaluate across `CICIoMT2024` and session-grouped splits to improve cross-session robustness, and export full ROC/PR curve arrays alongside federated PR-AUC metrics.

---

## License

This project is released under the terms specified in [LICENSE](LICENSE).
