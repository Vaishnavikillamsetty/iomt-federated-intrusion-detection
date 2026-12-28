# Federated Learning using LightGBM and Flower Framework for Real-Time Intrusion Detection in IoMT

**Final-year B.Tech project.** An ultra-lightweight, privacy-preserving intrusion detection
system for Internet of Medical Things (IoMT) edge gateways. Each gateway trains its part of a
**LightGBM** model on its own telemetry, and the gateways collaborate through the **Flower
(`flwr`)** federated framework, sharing only model weight adjustments protected by
**Secure Aggregation (Flower SecAgg+)** and **Differential Privacy**.

* What the abstract claims, and where each claim is implemented: [`ABSTRACT_ALIGNMENT.md`](ABSTRACT_ALIGNMENT.md)
* All measured numbers: [`results/FEDERATED_RESULTS.md`](results/FEDERATED_RESULTS.md)
* Known limits: [`GAPS.md`](GAPS.md)

> [!IMPORTANT]
> Research prototype. Federated training runs on one machine through Flower's simulation
> engine (real `ServerApp`, `ClientApp`s and SecAgg+ protocol), not on physical hospital
> gateways. The replay page streams recorded dataset traffic, not live packet capture. Not
> clinically validated.

---

## 1. Abstract

The proliferation of low-power Internet of Medical Things (IoMT) devices in healthcare
infrastructures presents severe cybersecurity challenges, demanding real time threat
detection without compromising patient data confidentiality. Existing centralized intrusion
detection methods introduce high network latency and data exposure risks by aggregating raw
telemetry on central servers. To mitigate these issues, this paper introduces an
ultra-lightweight, privacy preserving intrusion detection system combining LightGBM local
models with the open-source Flower (flwr) federated framework. Designed specifically for
resource-constrained edge gateways, the framework trains LightGBM classifiers locally on node
telemetry, sharing only model weight adjustments via Secure Aggregation and Differential
Privacy. The architecture undergoes primary evaluation on the WUSTL-EHMS-2020 dataset, with
cross-domain validation conducted on the multi-protocol ECU-IoHT and CICIoMT2024 datasets.
Experimental results demonstrate that the LightGBM Flower integration significantly lowers
memory overhead and execution latency compared to standard tree-based models, while
effectively classifying complex attack vectors such as DDoS, Data Injection, and
Man-in-the-Middle (MitM) threats. This system yields an adaptable, low-latency, and
privacy-compliant security framework optimized for modern IoMT edge networks.

**Keywords:** IoMT, Intrusion Detection System, Federated Learning, LightGBM, Flower
Framework, Edge Computing, Differential Privacy, Network Security.

---

## 2. How the federated LightGBM works

```mermaid
flowchart LR
    subgraph G["IoMT edge gateways (Flower ClientApps)"]
        C1["Gateway 1<br/>local telemetry"]
        C2["Gateway 2<br/>local telemetry"]
        C3["Gateway 3<br/>local telemetry"]
    end
    S["Flower ServerApp<br/>FedLGBMStrategy<br/>(grows LightGBM trees)"]
    C1 -- "clipped + DP-noised<br/>gradient histograms" --> A["Flower SecAgg+<br/>(server sees only the sum)"]
    C2 --> A
    C3 --> A
    A --> S
    S -- "global LightGBM model" --> C1
    S --> C2
    S --> C3
    S --> M["models/fedlgbm/*.txt<br/>(standard LightGBM model)"]
    M --> API["FastAPI /predict + replay"] --> UI["React SOC dashboard"]
```

1. **Bin boundaries (round 1).** Each gateway counts its values on a fixed public grid, adds
   DP noise, and SecAgg+ sums the counts. The server turns the sum into LightGBM bin
   boundaries (and a starting score from the noisy label counts).
2. **Tree growing (every later round).** The server broadcasts the global LightGBM model.
   Each gateway scores its own records with it (`lightgbm.Booster`), computes LightGBM
   gradients / hessians, clips each record's contribution, builds histograms for one tree
   level, adds its share of Gaussian noise, and sends them through SecAgg+.
3. The server picks splits and leaf weights from the summed histograms, exactly like
   LightGBM's histogram algorithm, and appends the trees to a normal LightGBM model.
4. Privacy loss of the whole run is (ε, δ = 1e-5)-DP, accounted with Opacus' RDP accountant.

Code: [`federated_learning/fedlgbm.py`](federated_learning/fedlgbm.py) (start here: it lists the files below),
[`bins.py`](federated_learning/bins.py) (bins),
[`gateway_trainer.py`](federated_learning/gateway_trainer.py) (work inside one gateway),
[`privacy_noise.py`](federated_learning/privacy_noise.py) (clipping and noise),
[`server_trees.py`](federated_learning/server_trees.py) (tree growing on the server),
[`tree_model.py`](federated_learning/tree_model.py) (trees and LightGBM file),
[`settings.py`](federated_learning/settings.py) (all settings),
[`federated_learning/flower_app.py`](federated_learning/flower_app.py) (Flower apps + SecAgg+),
[`federated_learning/fl_data.py`](federated_learning/fl_data.py) and [`splits.py`](federated_learning/splits.py) (datasets and partitions),
[`scores.py`](federated_learning/scores.py) (test scores),
[`federated_learning/run_experiments.py`](federated_learning/run_experiments.py) (experiment grid),
[`benchmarks/federated_efficiency.py`](benchmarks/federated_efficiency.py) (edge benchmark).

---

## 3. Datasets

| Dataset | Role | Records used | Attack classes | Split |
|---|---|---|---|---|
| WUSTL-EHMS-2020 | primary | 13,054 train / 3,264 test, 31 features (network + vitals) | Spoofing (MitM), Data Alteration (data injection) | stratified 80/20 |
| ECU-IoHT | cross-domain | 91,749 train / 19,458 test, 14 features | Smurf, DoS (DDoS), ARP Spoofing (MitM), Nmap scan | 30-second time windows held out |
| CICIoMT2024 (WiFi + MQTT) | cross-domain | 975,408 train / 1,614,182 test, 45 features | DDoS / DoS floods, ARP Spoofing (MitM), MQTT malformed data (injection), recon | official capture-disjoint train / test files |

Label mapping: [`data/LABEL_MAP.md`](data/LABEL_MAP.md). WUSTL has no DDoS and ECU-IoHT has no
data injection; the CICIoMT2024 Bluetooth subset is not in the repository (see `GAPS.md`).

---

## 4. Results at a glance

Headline setting: 3 gateways, SecAgg+, ε = 10, IID. Full tables (ε = 1, 5, 10, no DP; IID and
non-IID; per class; repeated seeds) are in [`results/FEDERATED_RESULTS.md`](results/FEDERATED_RESULTS.md).

| Dataset | Binary Attack F1 (ε = 10) | Binary Attack F1 (no DP) | Multiclass macro F1 (ε = 10) | Multiclass macro F1 (no DP) |
|---|---:|---:|---:|---:|
| WUSTL-EHMS-2020 | 59.9% | 84.5% | 66.3% | 89.7% |
| ECU-IoHT | 99.9% | 97.1% | 99.3% | 100.0% |
| CICIoMT2024 | 99.8% | 99.9% | 79.2% | 85.8% |

Edge benchmark (WUSTL, 1 CPU core): the federated LightGBM detector runs in **0.019 ms per
record** with **1.5 MB** of RAM, against 1.03 ms / 9.4 MB for federated XGBoost and
20–22 ms / 69–162 MB for RandomForest and ExtraTrees. Exceptions are listed in
`ABSTRACT_ALIGNMENT.md`.

These WUSTL scores use a row-by-row split. With whole attack bursts kept apart, WUSTL Attack F1
is 62.1% at ε = 10 and 57.8% without DP. Report both.

---

## 5. Quick start (federated pipeline)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tasks.py prepare-data      # cache the 3 datasets (CICIoMT2024 takes a few minutes)
python tasks.py federated-quick   # one Flower + SecAgg+ + DP run (WUSTL, binary, eps=10)
python tasks.py federated         # full grid, about 3 hours on 4 cores
python federated_learning/grouped_evaluation.py   # WUSTL test with whole attack bursts kept apart
python data_processing/make_raw_test_split.py     # rebuild the test-only replay file
python tasks.py fed-benchmark     # edge efficiency benchmark (1 core)
python federated_learning/report.py   # rebuild results/FEDERATED_RESULTS.md
```

Single run with options:

```bash
python federated_learning/flower_app.py --dataset ciciomt2024 --task multiclass --epsilon 10
```

Hard edge limits (needs Docker): `docker build -t iomt-edge . && docker run --rm --cpus=1 --memory=512m -v "$(pwd)/results:/app/results" iomt-edge`

---

## 6. Repository layout

* `federated_learning/` — **current pipeline:** `fedlgbm.py` (overview), `bins.py`, `gateway_trainer.py`, `privacy_noise.py`, `server_trees.py`, `tree_model.py`, `settings.py`, `flower_app.py`, `fl_data.py`, `splits.py`, `scores.py`, `run_experiments.py`, `report.py`. Earlier experiments kept for reference: `strategy.py` (soft voting), `dp_histogram_gbdt.py`, `secagg.py`, `privacy_sweep.py`, `multi_dataset.py`, `server.py`, `client.py`.
* `benchmarks/` — `federated_efficiency.py` (abstract's efficiency claim), plus the earlier `model_efficiency.py` and `edge_profile.py`.
* `data/loaders/` — loaders for WUSTL-EHMS-2020, ECU-IoHT and CICIoMT2024.
* `models/fedlgbm/` — trained federated LightGBM models (`<dataset>/<task>/<partition>/eps<ε>_seed<seed>.txt`) and API preprocessors.
* `results/metrics/fedlgbm/` — one JSON per run plus `summary.json`; `results/federated_efficiency.json`.
* `backend/`, `frontend/` — FastAPI service and React SOC dashboard (sections below).
* `privacy/`, `local_model/`, `data_processing/` — earlier phases.
* `docs/archive/` — earlier plans, reviews, audits and the previous README sections.

---

## 7. FastAPI Backend (`backend/`)

Configured via `create_app()` in `backend/main.py` using cached startup singletons (`AuthService`, `UnifiedModelService`, `PreprocessingService`, `InferenceCoordinator`, `ReplayService`, `MetricsService`, `SystemService`):

| Method | Endpoint | Required Role | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Returns startup health, loaded model IDs (`centralized_baseline`, `federated_iid`, `federated_non_iid`), uptime, or HTTP `503` with path-redacted startup error details. |
| `GET` | `/auth/mode` | Public | Reports active environment (`development` / `production`) and whether local development demo credentials are enabled (never exposes secrets). |
| `POST` | `/auth/token` | Public | OAuth2 Password token endpoint (`application/x-www-form-urlencoded`, treating `username` as the user's email address) used by Swagger UI Authorize to auto-issue and attach `HS256` Bearer JWTs. |
| `POST` | `/auth/login` | Public | Verifies JSON email and password against salted bcrypt digests (`AuthService`) and returns a signed `HS256` Bearer JWT (`expires_in` seconds) plus user profile. Returns `429` after 5 failed tries for one account from one address, for one minute. |
| `GET` | `/auth/me` | `admin`, `analyst`, `viewer` | Validates the OAuth2 Bearer JWT and returns the authenticated user's `email`, `name`, and `role`. |
| `GET` | `/models` | `admin`, `analyst`, `viewer` | Lists available authoritative Phase 3/4 models, normalized weights, `decision_threshold`, `max_batch_size` (`500`), 31 feature names, and relative `artifact_paths`. |
| `GET` | `/metrics/overview` | `admin`, `analyst`, `viewer` | Read-only consolidated metrics across `baseline_evaluation.json`, `federated_evaluation.json`, `comparative_experiments.json`, Stage 1b, and Option C summaries. |
| `POST` | `/predict` | `admin`, `analyst` | Single-record binary prediction (`raw_wustl` or `prescaled_processed`), returning label, `attack_probability`, latency, and per-client probabilities (for federated models). |
| `POST` | `/predict/batch` | `admin`, `analyst` | Bounded batch prediction (`1–500` records per request). |
| `GET` | `/replay/status` | `admin`, `analyst`, `viewer` | Returns replay lifecycle state (`stopped`, `running`, `stopping`, `completed`, `error`), operational counters, and post-hoc evaluation summary. |
| `GET` | `/replay/events` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 500`) scored prediction events. |
| `GET` | `/replay/alerts` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 200`) model-predicted attack alerts (`high` / `medium`), strictly independent of CSV ground-truth labels. |
| `POST` | `/replay/start` | `admin` only | Starts incremental chunked CSV replay (`wustl_raw_test` by default, `wustl_processed_test` or `wustl_raw`, `batch_size` `1–100`, `interval_ms` `0–10000`, optional `max_records`). Returns `409` on conflict. |
| `POST` | `/replay/stop` | `admin` only | Signals deterministic worker shutdown cleanly. |
| `GET` | `/monitoring/system` | `admin` only | Host-machine CPU %, RAM %, and backend uptime via `psutil` (`measurement_scope: host_application_machine_only_not_iomt_medical_device`). |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Public (dev) | Interactive OpenAPI schema/UI with OAuth2 Password (`OAuth2PasswordBearer`) Authorize support via email/password (disabled when `IOMT_DISABLE_DOCS=1`). |

**Authentication, RBAC & Baseline Hardening:**
* `AuthService` (`backend/services/auth.py`) enforces `PyJWT` (`HS256` explicit algorithm whitelist + required `sub`, `role`, `iat`, `exp` claims), `OAuth2PasswordBearer(tokenUrl="/auth/token")` (`Authorization: Bearer` extraction and OpenAPI integration), and salted `bcrypt` password verification (`verify_password` equalizes work on unknown emails). Never serves plaintext passwords or hashes.
* Local dev demo accounts (`admin`, `analyst`, `viewer`) are automatically disabled when `IOMT_ENV=production`, `IOMT_ENABLE_DEMO_AUTH=false`, or `IOMT_USERS_JSON` is provided; production mode fails closed (`AuthConfigurationError` -> `503`) if a 32+ char `IOMT_JWT_SECRET` or `IOMT_USERS_JSON` is missing.
* `InferenceCoordinator` serializes model calls via `BoundedSemaphore(1)` + ordered per-model locks to keep background replay and interactive `/predict` calls thread-safe and deadlock-free.
* Enforces a `2 MiB` HTTP request body limit (`HTTP 413`), Pydantic caps (`extra="forbid"`, non-finite `NaN`/`Inf` rejection, `<= 64` feature keys, `<= 128` char string values), path-redacted HTTP errors (`backend/services/security_utils.py`), CORS defaults restricted to loopback Vite dev origins, and baseline response security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`).

---

## 8. React SOC Dashboard (`frontend/`)

Built with React 18, TypeScript (`strict: true`), Vite, and **Clinical Precision SOC** dark styling (`#09090B` `240px` sticky sidebar, `#0C0C0E` full-width workspace, `48px` sticky utility topbar, `1px` structured `#27272A` card grid in `frontend/src/styles/tokens.css`):
1. **Authentication & Protected RBAC Routing (`LoginPage.tsx`, `AuthContext.tsx`, `RouterContext.tsx`, `AccessDeniedPage.tsx`):** Split-screen login workspace storing JWT tokens in `sessionStorage` (`iomt_soc_access_token`), restoring sessions via `GET /auth/me`, redirecting unauthenticated visitors to `/login`, logging out on `401` token expiry, showing dev-only demo quick-fill buttons only when `/auth/mode` reports `demo_auth_enabled=true` alongside `frontend/.env.development` flags, and rendering `403 — Access Denied` when an authenticated user opens a route above their role scope.
2. **Overview (`OverviewPage.tsx`):** Backend health + Retry controls, 4-column KPI strip, sortable comparison matrices (`Centralized Baseline`, `Federated IID`, `Federated Non-IID`, ablation experiments), baseline `PR-AUC` (`0.9577`), keyboard-focusable Grouped Performance SVG bar chart & Binary Class Donut (`N=3,264`), Confusion Matrix Heatmaps, Top-10 Baseline Feature Importance bars, per-client IID/Non-IID comparison charts, and Phase 5 Option C discontinuation notes.
3. **Recorded Traffic Replay (`ReplayPage.tsx`):** Horizontal toolbar (`Admin` start/stop controls, `Analyst` disabled controls with keyboard-focusable `Requires Admin role` tooltip, `Viewer` read-only auditor badge with Start/Stop hidden), polls `/replay/{status,events,alerts}` while active, displays operational counters, Class Distribution Donut, Alert Severity breakdown, Sequential Attack Probability Line Chart, filterable/searchable Alerts & Events tables, and separated post-hoc ground-truth evaluation.
4. **Prediction Lab (`PredictPage.tsx`, `admin` & `analyst`):** Split-pane IDE workspace with 1-click authentic `WUSTL-EHMS-2020` sample loaders (`Load Sample Normal Record`, `Load Sample Attack Record` across `prescaled_processed` and `raw_wustl`), JSON formatter, client validation, single/batch (`<= 500`) inference visualizations, per-client soft-vote meters, and raw response JSON inspector.
5. **System Monitoring (`SystemPage.tsx`, `admin` only):** Polls `GET /monitoring/system` every `3000ms` to plot real session-only CPU and RAM trends (`<= 30` samples, zero fabricated history), explicitly surfacing host-machine telemetry scope and polling recovery.

---

## 9. Installation & Setup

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
* `models/fedlgbm/<dataset>/{binary,multiclass}/iid/{eps10_seed42.txt, epsinf_seed42.txt}` and `models/fedlgbm/<dataset>/preprocessor.joblib` (federated LightGBM models served by the API)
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

## 10. How to Run Backend & Frontend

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
.venv\Scripts\python.exe federated_learning/server.py      # earlier soft-voting experiment
.venv\Scripts\python.exe tasks.py federated               # current Flower + SecAgg+ + DP pipeline
```

---

## 11. How to Run Tests

Run every Python test with one command:

```powershell
.venv\Scripts\python.exe tasks.py test
```

Each file can also be run alone, and the frontend uses Vitest + TypeScript:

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

# Federated LightGBM core: binning, LightGBM export parity, DP calibration, per-record sensitivity
# (set RUN_FLOWER_TESTS=1 to also run a short Flower + SecAgg+ simulation)
.venv\Scripts\python.exe -m pytest tests/test_fedlgbm.py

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

## 12. Limitations

See [`GAPS.md`](GAPS.md). In short: single-machine Flower simulation; DP lowers accuracy on the
small WUSTL-EHMS-2020 dataset (especially Spoofing / MitM); the hard 1-core / 512 MB Docker
limit was not run on this host; WUSTL has no DDoS class and the CICIoMT2024 Bluetooth subset
is absent.

---

## License

This project is released under the terms specified in [LICENSE](LICENSE).
