# Federated Learning using LightGBM and Flower Framework for Real-Time Intrusion Detection in IoMT

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-F2B705?style=flat&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat&logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat&logo=typescript&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)

**Live site:** https://iomt-intrusion-detection.onrender.com
The dashboard needs a team password. The free server sleeps when nobody uses it, so the first visit can take a minute or more. Section 10 shows how to run it yourself, with demo accounts.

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
| WUSTL-EHMS-2020 | primary | 16,318 records in 5 test parts (about 13,054 train / 3,264 test each time), 31 features (network + vitals) | Spoofing (MitM), Data Alteration (data injection) | whole attack bursts kept apart |
| ECU-IoHT | cross-domain | 91,749 train / 19,458 test, 14 features | Smurf, DoS (DDoS), ARP Spoofing (MitM), Nmap scan | 30-second time windows held out |
| CICIoMT2024 (WiFi + MQTT) | cross-domain | 975,408 train / 1,614,182 test, 45 features | DDoS / DoS floods, ARP Spoofing (MitM), MQTT malformed data (injection), recon | official capture-disjoint train / test files |

Label mapping: [`data/LABEL_MAP.md`](data/LABEL_MAP.md). WUSTL has no DDoS and ECU-IoHT has no
data injection; the CICIoMT2024 Bluetooth subset is not in the repository (see `GAPS.md`).

---

## 4. Results at a glance

Main setting: 3 gateways, SecAgg+, ε = 10, IID. Every score is an average of several runs, because the
privacy noise is random. All tables are in [`results/FEDERATED_RESULTS.md`](results/FEDERATED_RESULTS.md).

| Dataset | Attack F1 (ε = 10) | Lowest to highest run | Attack F1 (no noise) | Macro F1 (ε = 10) | Macro F1 (no noise) |
|---|---:|---:|---:|---:|---:|
| WUSTL-EHMS-2020 | **62.1%** (15 runs) | 55.8% to 74.2% | 57.8% | 66.0% | 67.8% |
| ECU-IoHT | **99.8%** (3 runs) | 99.7% to 99.9% | 97.0% | 99.3% | 100.0% |
| CICIoMT2024 | **99.8%** (3 runs) | 99.8% to 99.8% | 99.9% | 78.5% | 85.8% |

The WUSTL test is the harder one: a whole attack burst is only in training or only in the test. With all
data in one place, normal LightGBM gets 52.4% on the same test. Spoofing on WUSTL is a known limit: the
main model finds 5.2% of it (see [`GAPS.md`](GAPS.md)).

Size and speed (WUSTL, 1 CPU core): our model needs **0.02 ms per record** and **1.5 MB** of RAM, against
1.03 ms and 9.4 MB for federated XGBoost, and 20 to 22 ms and 69 to 162 MB for RandomForest and
ExtraTrees. Exceptions are listed in `ABSTRACT_ALIGNMENT.md`.

---

## 5. Quick start (federated pipeline)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tasks.py prepare-data      # cache the 3 datasets (CICIoMT2024 takes a few minutes)
python tasks.py federated-quick   # one Flower + SecAgg+ + DP run (WUSTL, binary, eps=10)
python tasks.py federated         # full grid, about 3 hours on 4 cores
python tasks.py wustl-test        # main WUSTL test: whole attack bursts kept apart
python data_processing/make_raw_test_split.py     # rebuild the test-only replay files of all three datasets
python tasks.py fed-benchmark     # edge efficiency benchmark (1 core)
python tasks.py train-comparison  # comparison models: all data in one place, soft voting
python tasks.py report            # rebuild results/FEDERATED_RESULTS.md
```

Single run with options:

```bash
python federated_learning/flower_app.py --dataset ciciomt2024 --task multiclass --epsilon 10
```

Hard edge limits (needs Docker): `docker build -t iomt-edge . && docker run --rm --cpus=1 --memory=512m -v "$(pwd)/results:/app/results" iomt-edge`

---

## 6. Repository layout

* `federated_learning/` — the method: `fedlgbm.py` (overview), `bins.py`, `gateway_trainer.py`, `privacy_noise.py`, `server_trees.py`, `tree_model.py`, `settings.py`, `flower_app.py`, `fl_data.py`, `splits.py`, `scores.py`. Experiments: `run_experiments.py`, `grouped_evaluation.py` (main WUSTL test), `report.py`. Comparison models: `multi_dataset.py`, `strategy.py`.
* `benchmarks/federated_efficiency.py` — size and speed of our model and of other tree models.
* `data_processing/` — cleans WUSTL and makes the test files for the replay page.
* `data/loaders/` — loaders for WUSTL-EHMS-2020, ECU-IoHT and CICIoMT2024.
* `models/fedlgbm/` — trained federated LightGBM models (`<dataset>/<task>/<partition>/eps<ε>_seed<seed>.txt`) and API preprocessors.
* `results/metrics/fedlgbm/` — one JSON per run plus `summary.json`; `results/federated_efficiency.json`.
* `backend/`, `frontend/` — FastAPI service and React SOC dashboard (sections below).
* `docker/`, `compose.yaml`, `render.yaml` — run the website and backend together, on a computer or online. (The `Dockerfile` in the main folder is only for the edge speed test.)
* `docs/archive/` — earlier plans and reviews, and the results of earlier experiments (`old_results/`). The code of those experiments is in the Git history.

---

## 7. FastAPI Backend (`backend/`)

Configured via `create_app()` in `backend/main.py` using cached startup singletons (`AuthService`, `UnifiedModelService`, `InferenceCoordinator`, `ReplayService`, `MetricsService`, `SystemService`):

| Method | Endpoint | Required Role | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Returns startup health, the IDs of the 30 loaded models, uptime, or HTTP `503` with path-redacted startup error details (in `production` only a general text; the reason is in the log). |
| `GET` | `/auth/mode` | Public | Reports active environment (`development` / `production`) and whether local development demo credentials are enabled (never exposes secrets). |
| `POST` | `/auth/token` | Public | OAuth2 Password token endpoint (`application/x-www-form-urlencoded`, treating `username` as the user's email address) used by Swagger UI Authorize to auto-issue and attach `HS256` Bearer JWTs. |
| `POST` | `/auth/login` | Public | Verifies JSON email and password against salted bcrypt digests (`AuthService`) and returns a signed `HS256` Bearer JWT (`expires_in` seconds) plus user profile. Returns `429` after 5 failed tries for one account from one address, for one minute. |
| `GET` | `/auth/me` | `admin`, `analyst`, `viewer` | Validates the OAuth2 Bearer JWT and returns the authenticated user's `email`, `name`, and `role`. |
| `GET` | `/models` | `admin`, `analyst`, `viewer` | Lists the loaded models, gateway weights, `decision_threshold`, `max_batch_size` (`500`), 31 feature names, and relative `artifact_paths`. |
| `GET` | `/metrics/dashboard` | `admin`, `analyst`, `viewer` | The scores of all three datasets in one answer. The Overview and Privacy pages use it. |
| `GET` | `/predict/samples` | `admin`, `analyst` | Real test records of each dataset, for the sample buttons of the Prediction Lab. |
| `POST` | `/predict` | `admin`, `analyst` | Single-record binary prediction (`raw_wustl` or `raw_dataset`), returning label, `attack_probability`, latency, and per-client probabilities (for federated models). |
| `POST` | `/predict/batch` | `admin`, `analyst` | Bounded batch prediction (`1–500` records per request). |
| `GET` | `/replay/status` | `admin`, `analyst`, `viewer` | Returns replay lifecycle state (`stopped`, `running`, `stopping`, `completed`, `error`), operational counters, and post-hoc evaluation summary. |
| `GET` | `/replay/events` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 500`) scored prediction events. |
| `GET` | `/replay/alerts` | `admin`, `analyst`, `viewer` | Returns recent bounded (`<= 200`) model-predicted attack alerts (`high` / `medium`), strictly independent of CSV ground-truth labels. |
| `POST` | `/replay/start` | `admin` only | Starts incremental chunked CSV replay (`wustl_raw_test` by default, `ecu_ioht_raw_test`, `ciciomt2024_raw_test`, `all_datasets_test` or `wustl_raw`, `batch_size` `1–100`, `interval_ms` `0–10000`, optional `max_records`). Returns `409` on conflict. |
| `POST` | `/replay/stop` | `admin` only | Signals deterministic worker shutdown cleanly. |
| `GET` | `/monitoring/system` | `admin` only | Host-machine CPU %, RAM %, and backend uptime via `psutil` (`measurement_scope: host_application_machine_only_not_iomt_medical_device`). |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Public (dev) | Interactive OpenAPI schema/UI with OAuth2 Password (`OAuth2PasswordBearer`) Authorize support via email/password (disabled in `production` and when `IOMT_DISABLE_DOCS=1`). |

**Authentication, RBAC & Baseline Hardening:**
* `AuthService` (`backend/services/auth.py`) enforces `PyJWT` (`HS256` explicit algorithm whitelist + required `sub`, `role`, `iat`, `exp` claims), `OAuth2PasswordBearer(tokenUrl="/auth/token")` (`Authorization: Bearer` extraction and OpenAPI integration), and salted `bcrypt` password verification (`verify_password` equalizes work on unknown emails). Never serves plaintext passwords or hashes.
* Local dev demo accounts (`admin`, `analyst`, `viewer`) are automatically disabled when `IOMT_ENV=production`, `IOMT_ENABLE_DEMO_AUTH=false`, or `IOMT_USERS_JSON` is provided; production mode fails closed (`AuthConfigurationError` -> `503`) if a 32+ char `IOMT_JWT_SECRET` or `IOMT_USERS_JSON` is missing.
* `InferenceCoordinator` serializes model calls via `BoundedSemaphore(1)` + ordered per-model locks to keep background replay and interactive `/predict` calls thread-safe and deadlock-free.
* Enforces a `2 MiB` HTTP request body limit (`HTTP 413`), Pydantic caps (`extra="forbid"`, non-finite `NaN`/`Inf` rejection, `<= 64` feature keys, `<= 128` char string values), path-redacted HTTP errors (`backend/services/security_utils.py`), CORS defaults restricted to loopback Vite dev origins, and baseline response security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`).
* `production` also sends `Strict-Transport-Security` and `Content-Security-Policy`, hides `/docs`, and replaces the details of `5xx` errors with a general text.
* No password is in the repository. In development the backend makes random demo passwords in `frontend/.env.development.local` (ignored by Git), and the demo buttons read them from there. To choose your own, change that file and restart the backend.

---

## 8. React SOC Dashboard (`frontend/`)

Built with React 18, TypeScript (`strict: true`) and Vite. Charts are small SVG/CSS components in `frontend/src/components/charts/`, and the moving pictures are SVG and CSS in `components/graphics/` and `styles/graphics.css`, so there is no chart or animation library to install. Every page shows all three datasets, each with one fixed colour (`frontend/src/datasets.ts`).

1. **Sign in (`LoginPage.tsx`, `AuthContext.tsx`, `RouterContext.tsx`, `AccessDeniedPage.tsx`):** Keeps the JWT token in `sessionStorage`, signs out when it expires (`401`), and shows "Access denied" for pages the role may not open. The demo buttons appear only in development.
2. **Overview (`OverviewPage.tsx`, parts in `pages/overview/`):** One card per dataset, how the system works as a moving picture with four steps, the attacks of the abstract, one dataset in detail, scores side by side, and model size and speed. All numbers come from one call, `GET /metrics/dashboard`.
3. **Recorded Traffic Replay (`ReplayPage.tsx`, `hooks/useReplay.ts`):** Plays the test records of all three datasets in turn, or of one dataset. Each record goes to the model of its own dataset, and a moving picture shows where the answers go. Only an admin can start and stop it.
4. **Prediction Lab (`PredictPage.tsx`, `admin` and `analyst`):** Checks one sample from each dataset at once, or your own record. The six most important values have their own fields, and all values or a list of records (up to 500) can be given as JSON.
5. **Privacy (`PrivacyPage.tsx`):** The three protections, the scores at every privacy level, and the comparison with training in one place.
6. **System Monitoring (`SystemPage.tsx`, `admin` only):** Processor and memory of the computer that runs the backend, and the loaded models of each dataset.

---

## 9. Installation & Setup

### Verified Prerequisites
* **Python:** `3.10.10` (verified in `.venv`)
* **Node.js & npm:** `Node.js v22.22.3` and `npm 10.9.8` (verified locally)
* **OS:** Commands below show Windows PowerShell (verified) and POSIX equivalents.

### Required Data & Artifact Files (Already Included in Repository)
To run the backend and dashboard without retraining:
* `dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv`
* `dataset/processed/`: `sample_records.json` and the test files of the replay (`*_raw_test.csv`)
* `models/multi/<dataset>/{binary,multiclass}/` and `models/multi/<dataset>/preprocessor.joblib` (comparison models)
* `models/fedlgbm/<dataset>/{binary,multiclass}/iid/{eps10_seed42.txt, epsinf_seed42.txt}` and `models/fedlgbm/<dataset>/preprocessor.joblib` (federated LightGBM models served by the API)
* `results/metrics/datasets_overview.json`, `results/metrics/datasets/`, `results/metrics/fedlgbm/` and `results/federated_efficiency*.json` (scores shown on the website)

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
cd frontend
npm install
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
| `IOMT_DEMO_{ADMIN,ANALYST,VIEWER}_{EMAIL,PASSWORD}` | Backend (`backend/services/auth.py`) | Optional overrides for dev-only demo identities (`@iomt-soc.local`); unset passwords come from `frontend/.env.development.local` |
| `IOMT_TEAM_PASSWORD`, `IOMT_ADMIN_PASSWORD` | Docker (`docker/website_server.py`) | Passwords of the public website: analyst and viewer / admin. The team password is required; without the admin password the admin account is off |
| `IOMT_CLIENT_IP_HEADER` | Backend (`backend/security.py`) | Not used. On a hosting service: the header that holds the real visitor address, for the login limit. Set it only if the service always overwrites this header |
| `IOMT_CORS_ORIGINS` | Backend (`backend/main.py`) | `http://localhost:5173,http://127.0.0.1:5173` (wildcard `*` entries are ignored) |
| `IOMT_DISABLE_DOCS` | Backend (`backend/main.py`) | Docs enabled in `development`, always off in `production`; set `1` / `true` / `yes` to disable `/docs`, `/redoc`, `/openapi.json` |
| `VITE_API_BASE_URL` | Frontend (`frontend/src/api/client.ts`) | `http://127.0.0.1:8000` (non-`http:`/`https:` values fall back to default) |
| `VITE_DEMO_AUTH_ENABLED` / `VITE_DEMO_*` | Frontend (`frontend/.env.development`, passwords in `.env.development.local`) | Dev-only quick-fill controls omitted from production `vite build` |

---

## 10. How to Run Backend & Frontend

### Easiest: Docker (website and backend together)
1. Copy `.env.example` to `.env` and write two different passwords in it (at least 10 characters each). Git ignores `.env`.
2. Start it:
```bash
docker compose up --build
```
Then open `http://localhost:8080` and sign in, for example as `admin@iomt-soc.local` with your admin password. Stop it with Ctrl+C.

### Web link for the team (Render, free plan)
Open <https://render.com/deploy?repo=https://github.com/Vaishnavikillamsetty/iomt-federated-intrusion-detection>,
sign in, type two different passwords of at least 10 characters, and press **Apply**:
`IOMT_TEAM_PASSWORD` is for `analyst@iomt-soc.local` and `viewer@iomt-soc.local`.
`IOMT_ADMIN_PASSWORD` is for `admin@iomt-soc.local`. Without it the admin account is off.
The demo accounts do not work on the web link. Render sends every visitor to HTTPS.
Without visitors for 15 minutes the free website sleeps, and the next visit takes a minute or more.
Settings: [`render.yaml`](render.yaml), [`docker/Dockerfile`](docker/Dockerfile).

### Without Docker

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
cd frontend
npm run dev
```
Then open `http://127.0.0.1:5173/` in Chrome/Edge/Firefox.

### Optional Production Frontend Build & Preview
```bash
npm --prefix frontend run build
npm --prefix frontend run preview
```

### Training again *(not needed for the demo)*
The commands are in section 5. They replace the saved models and scores.

---

## 11. How to Run Tests

Run every Python test with one command:

```powershell
.venv\Scripts\python.exe tasks.py test
```

One file alone, for example: `.venv\Scripts\python.exe -m pytest tests/test_model_service.py`

| File in `tests/` | What it checks |
|---|---|
| `test_fedlgbm.py` | Bins, trees, LightGBM file, privacy noise. Set `RUN_FLOWER_TESTS=1` to also run a short Flower + SecAgg+ training |
| `test_dataset_loaders.py`, `test_three_datasets.py` | Reading the datasets, models and scores of all three |
| `test_model_service.py` | Loading the models and predicting |
| `test_backend_api.py`, `test_api_contracts.py` | The running backend, all addresses |
| `test_replay_and_alerts.py` | The replay |
| `test_auth_rbac.py`, `test_security_hardening.py`, `test_public_website.py` | Sign-in, roles, safety checks, the public website |
| `test_review_fixes.py` | Mistakes that were found in reviews stay fixed |

### Frontend Typecheck, Tests & Production Build (Vitest)
```powershell
Set-Location frontend
npx tsc --noEmit
npm test
npm run build
```

---

## 12. Limitations

See [`GAPS.md`](GAPS.md). In short: Flower simulates the gateways on one computer; spoofing in
WUSTL-EHMS-2020 is hardly found (5.2%); the hard 1-core / 512 MB Docker limit was not run on this
host; WUSTL has no DDoS class and the CICIoMT2024 Bluetooth subset is absent.

---

## License

This project is released under the terms specified in [LICENSE](LICENSE).
