# Measured Experimental Results (`IoMT_Intrusion_Detection`)

## Current system: federated LightGBM + Flower + SecAgg+ + DP

The results for the system described in the abstract are generated into
[`results/FEDERATED_RESULTS.md`](results/FEDERATED_RESULTS.md) by
`python federated_learning/report.py`, from the per-run files in `results/metrics/fedlgbm/runs/`
and the edge benchmark in `results/federated_efficiency.json`. The claim-by-claim summary is
in [`ABSTRACT_ALIGNMENT.md`](ABSTRACT_ALIGNMENT.md).

The sections below are **earlier experiments** (centralized benchmark, soft-voting
federation, the first DP histogram prototype). They are kept for comparison and history.

---

Every metric in this document is taken verbatim from an executed run and its saved JSON/CSV artifact in this repository. No numbers are hardcoded, interpolated, or fabricated.

---

## 1. Comparative Tree-Model Efficiency Benchmark (WUSTL-EHMS-2020)

- **Command:** `python tasks.py benchmark` (runs `benchmarks/model_efficiency.py`)
- **Saved Artifacts:** `results/model_efficiency.json`, `results/model_efficiency.csv`
- **Protocol:** Identical stratified 80/20 split of `dataset/processed/{train,test}.csv` (31 clean features, 13,054 train / 3,264 test), 5 seeds (`42, 43, 44, 45, 46`), isolated single-threaded subprocesses (`n_jobs=1`).
- **Headline Memory Metric:** `Model-Only Memory (MB)` = `model_load_rss_delta_mb + inference_tracemalloc_peak_mb` (isolating model footprint from the ~140 MB Python/NumPy/scikit-learn baseline RSS).

| Model | Serialized Size (KB) | Model-Only Mem (MB) | Peak RSS (MB) | Fit Time (s) | 1-Rec p50 / p95 (ms) | Batch-500 p50 / p95 (ms) | Accuracy (%) | Attack F1 (%) | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | 1030.7 ± 1.5 | **5.03 ± 0.13** | 148.2 ± 0.6 | 0.254 ± 0.011 | 0.523 / 0.728 | 1.976 / 2.215 | **97.32 ± 0.04** | **88.90 ± 0.21** | **0.9886 ± 0.0005** | **0.9580 ± 0.0017** |
| **XGBoost** | 663.1 ± 5.4 | 2.88 ± 0.07 | 146.8 ± 0.4 | 0.244 ± 0.007 | 0.425 / 0.491 | 1.012 / 1.135 | 96.15 ± 0.10 | 83.48 ± 0.46 | 0.9600 ± 0.0020 | 0.9163 ± 0.0033 |
| **DecisionTree** | 88.6 ± 0.8 | 0.24 ± 0.01 | 140.3 ± 0.6 | 0.068 ± 0.004 | 0.131 / 0.179 | 0.289 / 0.340 | 95.14 ± 0.09 | 79.56 ± 0.35 | 0.8759 ± 0.0020 | 0.7069 ± 0.0035 |
| **RandomForest** | 34993.6 ± 175.4 | 36.85 ± 0.28 | 176.8 ± 0.5 | 2.453 ± 0.059 | 8.738 / 9.259 | 14.371 / 14.872 | 94.08 ± 0.06 | 70.70 ± 0.35 | 0.9647 ± 0.0008 | 0.9161 ± 0.0012 |
| **ExtraTrees** | 100371.2 ± 452.9 | 104.41 ± 0.45 | 245.4 ± 0.8 | 1.106 ± 0.036 | 8.434 / 9.210 | 17.850 / 18.707 | 94.33 ± 0.07 | 72.24 ± 0.42 | 0.9547 ± 0.0008 | 0.9036 ± 0.0016 |

**Honest Interpretation:** LightGBM dramatically lowers serialized size, model-only memory, and inference latency compared to bagging tree ensembles (`RandomForest`: 34× larger size, 7.3× higher model-only RAM, 16.7× slower 1-record latency; `ExtraTrees`: 97× larger size, 20.8× higher model-only RAM, 16.1× slower 1-record latency) while achieving the highest Attack F1 (**88.90%**), ROC-AUC (**0.9886**), and PR-AUC (**0.9580**). A single `DecisionTree` and `XGBoost` have smaller disk/RAM footprints and faster single-record latency, at the cost of −9.34% and −5.42% Attack F1 respectively.

---

## 2. Multi-Dataset Binary & Multi-Class Validation (Centralized vs. Flower FL)

- **Command:** `python tasks.py train-all` (runs `federated_learning/multi_dataset.py`)
- **Saved Artifacts:** `results/metrics/datasets_overview.json`, `results/metrics/datasets/{wustl_ehms,ecu_ioht,ciciomt2024}.json`
- **Label Mapping Documentation:** `data/LABEL_MAP.md`
- **Seed & FL Setup:** `seed=42`, 3 Flower clients (`FedSoftVotingStrategy`, `server_round=1`), Non-IID partitioned via Dirichlet `alpha=0.5`.

### 2A. Binary Intrusion Detection (Normal vs. Attack)

| Dataset | Split Protocol | Method | Accuracy (%) | Attack F1 (%) | ROC-AUC | PR-AUC |
|---|---|---|---:|---:|---:|---:|
| **WUSTL-EHMS-2020** (31 feat, 16,318 rows) | Stratified 80/20 (`N_test=3,264`) | Centralized | 96.97 | 88.17 | 0.9877 | 0.9577 |
| **WUSTL-EHMS-2020** | Stratified 80/20 | Flower IID | 95.31 | 80.00 | 0.9718 | 0.9016 |
| **WUSTL-EHMS-2020** | Stratified 80/20 | Flower Non-IID (α=0.5) | 94.12 | 69.43 | 0.9613 | 0.8768 |
| **WUSTL-EHMS-2020** | **`Block_ID` GroupShuffleSplit (Ablation)** | Centralized | **85.32** | **20.55** | **0.5900** | 0.3652 |
| **ECU-IoHT** (14 wire-header feat, 111,207 rows) | `time_window_30s` GroupShuffleSplit | Centralized | 94.74 | 97.05 | 1.0000 | 1.0000 |
| **ECU-IoHT** | `time_window_30s` GroupShuffleSplit | Flower IID | 94.74 | 97.05 | 1.0000 | 1.0000 |
| **ECU-IoHT** | `time_window_30s` GroupShuffleSplit | Flower Non-IID (α=0.5) | 94.74 | 97.05 | 0.9984 | 0.9998 |
| **CICIoMT2024** (WiFi+MQTT, 45 feat, 8.77M rows) | Official Capture-Split (`N_test=1,614,182`) | Centralized | 99.89 | 99.94 | 1.0000 | 1.0000 |
| **CICIoMT2024** (WiFi+MQTT) | Official Capture-Split (`N_test=1,614,182`) | Flower IID | 99.86 | 99.93 | 1.0000 | 1.0000 |
| **CICIoMT2024** (WiFi+MQTT) | Official Capture-Split (`N_test=1,614,182`) | Flower Non-IID (α=0.5) | 99.82 | 99.91 | 1.0000 | 1.0000 |

### 2B. Multi-Class Real Attack Classification

| Dataset | Classes | Method | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | ROC-AUC OVR |
|---|---|---|---:|---:|---:|---:|
| **WUSTL-EHMS-2020** | 3 (`Normal`, `Spoofing`, `Data Alteration`) | Centralized | 97.27 | 93.23 | 97.24 | 0.9854 |
| **WUSTL-EHMS-2020** | 3 | Flower IID | 95.47 | 86.81 | 95.21 | 0.9718 |
| **WUSTL-EHMS-2020** | 3 | Flower Non-IID (α=0.5) | 94.12 | 74.67 | 93.41 | 0.9614 |
| **ECU-IoHT** | 5 (`No Attack`, `ARP Spoofing`, `DoS Attack`, `Nmap Port Scan`, `Smurf Attack`) | Centralized / IID / Non-IID | 100.00 | 100.00 | 100.00 | 1.0000 |
| **CICIoMT2024** (WiFi+MQTT) | 5 Families (`Normal`, `DDoS_DoS`, `MitM_Spoofing`, `Data_Alteration_Injection`, `Recon`) | Centralized | 99.70 | 84.86 | 99.70 | 0.9968 |
| **CICIoMT2024** (WiFi+MQTT) | 5 Families | Flower IID | 99.69 | 84.98 | 99.69 | 0.9949 |
| **CICIoMT2024** (WiFi+MQTT) | 5 Families | Flower Non-IID (α=0.5) | 99.73 | 86.33 | 99.73 | 0.9970 |

**Dataset Scope & Honesty Notes:**
- **WUSTL-EHMS-2020 Session-Group Drop:** Under `Block_ID` `GroupShuffleSplit`, centralized Attack F1 drops from 88.17% to **20.55%** (ROC-AUC 0.5900) because WUSTL-EHMS-2020 contains only 34 contiguous capture blocks where attacks cluster in a few blocks, creating severe distribution shift across held-out blocks. Both random-stratified and group-aware splits are reported side by side.
- **ECU-IoHT Separability:** Even after stripping `No.`, `Time`, `Source`, `Destination`, raw `Info`, and `info_len` and splitting by 30-second time windows, ECU-IoHT classes remain protocol-distinct (e.g., ICMP=Smurf, ARP=ARP Spoofing, distinct TCP flags/packet lengths), yielding 100% multi-class accuracy on the test windows.
- **CICIoMT2024 Bluetooth Absent:** Only WiFi and MQTT CSV subsets exist on disk (`dataset/raw/CICIoMT2024/`); Bluetooth is absent and not claimed. `data/loaders/ciciomt2024.py` automatically discovers `bluetooth/` if added later. On CICIoMT2024 multi-class, `MitM_Spoofing` (ARP Spoofing) has Centralized F1 **40.72%** while `Data_Alteration_Injection` (MQTT Malformed) has **91.00%** and `DDoS_DoS` has **99.91%**.

---

## 3. Privacy-Preserving Federated Histogram GBDT (`SecAgg + RDP-DP`)

- **Command:** `python tasks.py privacy-sweep` (runs `federated_learning/privacy_sweep.py`)
- **Saved Artifacts:** `results/metrics/privacy_sweep.json`, `results/metrics/privacy_sweep.csv`, `models/privacy_dp/{federated_iid,federated_non_iid}/*.txt`
- **Mechanism:** `FedDPHistogramStrategy` (`federated_learning/dp_histogram_gbdt.py`) with pairwise X25519 + SHAKE-256 CTR Secure Aggregation over $\mathbb{Z}_{2^{61}-1}$ (`federated_learning/secagg.py`), per-sample L2 gradient/hessian clipping ($C=1.0$), Poisson subsampling ($q=0.35$), calibrated Gaussian noise, and Opacus `RDPAccountant` ($\delta = 10^{-5}$). Exported trees match LightGBM `Booster` inference with `0.0` max absolute difference.
- **Seeds:** 5 seeds (`42, 43, 44, 45, 46`) on WUSTL-EHMS-2020. See `GAPS.md` for trust-model and scaling assumptions.

| Partition | Setting ($\varepsilon$, $\delta=10^{-5}$) | Achieved $\varepsilon$ | Accuracy (%) | Attack F1 (%) | ROC-AUC |
|---|---|---:|---:|---:|---:|
| **IID (3 Clients)** | $\varepsilon = 1$ | 0.9992 | 92.16 ± 0.30 | 59.23 ± 1.38 | 0.7464 ± 0.0330 |
| **IID (3 Clients)** | $\varepsilon = 5$ | 4.9990 | 92.82 ± 0.09 | 61.94 ± 0.84 | 0.8366 ± 0.0093 |
| **IID (3 Clients)** | $\varepsilon = 10$ | 9.9983 | 92.48 ± 0.08 | 60.05 ± 0.31 | 0.8503 ± 0.0094 |
| **IID (3 Clients)** | $\varepsilon = \infty$ (SecAgg only) | $\infty$ | 93.85 ± 0.05 | 68.13 ± 0.21 | 0.8809 ± 0.0022 |
| **Non-IID ($\alpha=0.5$)** | $\varepsilon = 1$ | 0.9992 | 92.04 ± 0.51 | 58.62 ± 1.31 | 0.7646 ± 0.0172 |
| **Non-IID ($\alpha=0.5$)** | $\varepsilon = 5$ | 4.9990 | 92.90 ± 0.14 | 62.32 ± 1.21 | 0.8481 ± 0.0099 |
| **Non-IID ($\alpha=0.5$)** | $\varepsilon = 10$ | 9.9983 | 92.70 ± 0.22 | 61.38 ± 1.61 | 0.8556 ± 0.0107 |
| **Non-IID ($\alpha=0.5$)** | $\varepsilon = \infty$ (SecAgg only) | $\infty$ | 93.85 ± 0.05 | 68.13 ± 0.21 | 0.8809 ± 0.0022 |
| *Non-Private Baseline* | Phase 4 `FedSoftVoting` (IID, no DP) | $\infty$ | 95.68 | 82.08 | 0.9746 |
| *Deprecated Post-Hoc* | Stage 1b Leaf-Noise (Client 0) | nominal 1.0 | 50.29 | 12.46 | 0.3328 |

---

## 4. Constrained Edge Device Resource Profile (1 CPU Core / 512 MB Budget)

- **Command:** `python tasks.py edge-profile` (runs `benchmarks/edge_profile.py`)
- **Docker Reproducibility:** `docker build -t iomt-edge-profile . && docker run --rm --cpus=1 --memory=512m iomt-edge-profile`
- **Saved Artifacts:** `results/edge_profile.json`, `results/edge_profile.csv`
- **Measured Method on This Host:** `single_core_cpu_affinity_psutil_fallback` (Docker is not installed on this Windows host; measured via `psutil.Process.cpu_affinity([0])` + `OMP/BLAS/MKL/LightGBM num_threads=1` with explicit 512 MB RSS budget verification).

| Model | Privacy Tag | Artifact Size (KB) | Model-Only Mem (MB) | Peak RSS (MB) | 512 MB Fit | 1-Rec p50 / p95 (ms) | Batch-500 p50 (ms) | Throughput (rec/s) |
|---|---|---:|---:|---:|:---:|---:|---:|---:|
| `centralized_baseline` | Non-Private | 1039.6 | 0.78 | 121.6 | PASS | 1.472 / 2.384 | 18.80 | 26,594 |
| `federated_iid` | Non-Private Baseline | 1527.9 | 0.55 | 121.2 | PASS | 0.370 / 0.665 | 27.66 | 18,079 |
| `dp_hist_eps5_iid` | SecAgg + (5.0, 1e-5)-DP | **16.6** | **0.44** | **120.3** | **PASS** | **0.087 / 0.125** | **0.67** | **747,887** |
