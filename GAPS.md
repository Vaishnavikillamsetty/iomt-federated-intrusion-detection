# Known Cryptographic, Privacy, System, and Dataset Gaps (`GAPS.md`)

In accordance with strict scientific honesty, every claim or condition that cannot be satisfied end-to-end by the current prototype is explicitly recorded here rather than overstated.

---

## 1. Differential Privacy Scope & Non-Private Preprocessing

- **What IS formally accounted:** During federated training (`federated_learning/dp_histogram_gbdt.py`), `DPHistogramFlowerClient` applies Poisson record subsampling (`q = 0.35`), per-sample L2 gradient/hessian clipping (`||[g_i, 4h_i]||_2 <= C = 1.0`), calibrated Gaussian perturbation scaled to level sensitivity `C * sqrt(K)`, and cumulative composition tracking over `T * D = 90` rounds via Opacus `RDPAccountant` at `delta = 1e-5` (or fixed public bin grid at 0 cost).
- **Gap — Non-private preprocessing (`StandardScaler` & `LabelEncoder`):** The canonical WUSTL processed matrices (`dataset/processed/train.csv` and `test.csv`) were scaled once offline using sample means, standard deviations, and flag categories from `train.csv` *without* DP noise. Achieving strict end-to-end DP directly on raw unnormalized captures would require privately bounded feature ranges/scalers and is **not** claimed here.
- **Gap — Hyperparameter exploration:** Tree depth (`max_depth=3`), tree count (`n_trees=30`), and public `sinh` grid geometry were chosen on WUSTL-EHMS-2020 prior to fixing the final sweep without allocating extra meta-selection privacy budget.
- **Gap — Strong Privacy Utility Tradeoff (`epsilon = 1.0` vs. Non-Private Soft-Voting):** Even after replacing post-hoc leaf noise (`12.46%` Attack F1 in deprecated Stage 1b) with federated histogram GBDT (`~58–62%` Attack F1 at `epsilon = 5`–`10` and `~55%` at `epsilon = 1` across 5 seeds; see `results/metrics/privacy_sweep.json`), DP-private tree ensembles still lag non-private `FedSoftVoting` (`82.08%` Attack F1, `0.9746` ROC-AUC) because of level-wise bin noise accumulation and data-independent binning.

---

## 2. Secure Aggregation Threat Model & Simulation Boundary

- **What IS implemented (`federated_learning/secagg.py`):** Pairwise X25519 ECDH key exchange + SHAKE-256 CTR pseudorandom masks in prime field `Z_{2^61-1}` with fixed-point quantization (`scale = 10^6`). Every client sends only a masked `uint64` array; individual shares reveal zero cleartext histogram values (`> 1.9e18` uniform residues) and masks cancel upon summation.
- **Gap — Honest-but-curious, non-colluding server trust model:** Total Gaussian noise variance per round (`sigma_total^2`) is distributed equally across the `K = 3` clients (`sigma_local = sigma_total / sqrt(K)`). The cumulative `(epsilon, delta)` bound holds against a passive server observing ONLY the SecAgg aggregate sum. If `t` clients collude with the server and reveal their local noise vectors, effective noise variance shrinks by `(K - t) / K`.
- **Gap — No dropout recovery protocol:** Full Bonawitz et al. Shamir secret-sharing recovery for mid-round client dropouts is not needed in synchronous simulated rounds (`min_fit_clients == num_clients == 3`) and is not implemented.
- **Gap — In-process Flower simulation (`MockClientProxy`):** Clients and strategy exchange Flower `FitIns` / `FitRes` objects in-process on one host rather than over networked TLS/gRPC SuperLink/SuperNode transport.

---

## 3. Dataset Coverage & Cross-Session Generalization Gaps

- **Gap — CICIoMT2024 Bluetooth subset absent:** Only `wifi and mqtt/` CSVs exist under `dataset/raw/CICIoMT2024/` on disk. Bluetooth traffic is omitted from all reported metrics and automatically supported only if CSVs are later placed under `dataset/raw/CICIoMT2024/bluetooth/`.
- **Gap — ECU-IoHT missing `Data Alteration / Injection` class:** `ECU_IoHT.xlsx` contains `No Attack`, `Smurf Attack`, `DoS Attack`, `ARP Spoofing`, and `Nmap Port Scan`; no data injection labels exist, so none are claimed.
- **Gap — WUSTL missing `DDoS / Recon` and Session-Group drop:** WUSTL-EHMS-2020 has `Normal`, `Spoofing`, and `Data Alteration` only, and contiguous `Block_ID` session-group generalization drops sharply to `~19.5–20.6%` Attack F1 (`~0.58–0.59` ROC-AUC) vs. `~88–89%` on row-stratified random splits (`results/metrics/comparative_experiments.json` & `results/metrics/datasets/wustl_ehms.json`).

---

## 4. Edge Execution Environment Gap

- **Gap — Windows host lacks Docker daemon & GNU Make:** While a reproducible Linux `Dockerfile` and `Makefile` are provided, measured edge resource profiling (`benchmarks/edge_profile.py`) on this Windows host uses single-core process CPU affinity (`psutil.Process.cpu_affinity`) + memory instrumentation rather than Linux cgroups (`docker run --cpus=1 --memory=512m`). Real embedded ARM/Raspberry Pi hardware timing was not measured here.
