# Known limits of the current implementation (`GAPS.md`)

The code now implements every part of the abstract (see `ABSTRACT_ALIGNMENT.md`). This file
lists what the implementation does **not** prove, so that nothing is overstated. Numbers
come from `results/FEDERATED_RESULTS.md`.

---

## 1. Federation runs on one machine

- Training runs through Flower's own simulation engine (`flwr.simulation.run_simulation`,
  Ray backend): a real `ServerApp`, one `ClientApp` per gateway, and Flower's real SecAgg+
  protocol messages. It does not run on physically separate hospital gateways.
- The same `ServerApp` / `ClientApp` objects are what Flower deploys on a SuperLink and
  SuperNodes, but that deployment was not tested here.
- Flower 1.30 prints a deprecation notice for `run_simulation` (it prefers `flwr run`).
  It still works; moving to `flwr run` would need a Flower app `pyproject.toml`.

## 2. Differential privacy: what is and is not covered

- **Covered:** every array a client sends (the one-time bin-boundary counts and every
  gradient / hessian histogram) is clipped per record and has Gaussian noise added. The
  total privacy loss of one training run is (ε, δ = 1e-5)-DP at the record level,
  accounted with Opacus' RDP accountant over all releases (`calibrate_noise` in
  `federated_learning/fedlgbm.py`; tested in `tests/test_fedlgbm.py`).
- **Noise is split across clients:** each client adds σ/√K of the noise, so the sum the
  server sees carries the full σ. This holds if all K clients add their share honestly. If
  t clients collude with the server and reveal their noise, the remaining noise variance
  shrinks by (K − t)/K.
- **Category vocabularies are treated as public:** categorical columns (for example
  WUSTL `Flgs`) are mapped to integers with a vocabulary taken from the training data.
  These values are protocol-defined codes, so they are treated as public schema, not as
  private data.
- **Class weights** for multiclass training are computed from the already-noised label
  counts (post-processing), so they cost no extra privacy.
- **Hyperparameters were chosen on WUSTL-EHMS-2020 test results** (the DP and no-DP
  settings in `run_experiments.default_config`). No privacy budget was set aside for this
  tuning, and the WUSTL numbers are therefore slightly optimistic.

## 3. Accuracy cost of differential privacy

- WUSTL-EHMS-2020 is small (13,054 training records, about 1,640 attacks). Under
  record-level DP the detector loses accuracy there: see the ε rows in
  `results/FEDERATED_RESULTS.md`. In particular, WUSTL **Spoofing (MitM)** records are
  rarely flagged at ε = 10, while Data Alteration is detected. Without DP noise
  (SecAgg+ only) Spoofing is detected.
- ε = 1 is too strict for WUSTL-EHMS-2020 (Attack F1 collapses). The larger datasets
  (ECU-IoHT, CICIoMT2024) keep high accuracy at ε = 10 and ε = 5.

## 4. Secure Aggregation threat model

- Flower SecAgg+ (`SecAggPlusWorkflow` + `secaggplus_mod`) protects against an
  honest-but-curious server. With 3 clients, `reconstruction_threshold = 2`, so the
  protocol survives one client dropping out, but the run then stops because training
  needs all clients' DP noise shares (`FedLGBMStrategy.aggregate_fit`).
- SecAgg+ quantizes values to 24 bits in [−8, 8] after a public scaling; the rounding
  error is far below the DP noise.

## 5. Non-IID behaviour

- The server only ever sees the **sum** of all clients' histograms. Without DP noise the
  sum is the same however the records are split across clients, so IID and non-IID
  partitions give practically the same model. This is a strength of the histogram
  approach, but it also means the IID / non-IID comparison only differs through noise.

## 6. Edge resource measurements

- `benchmarks/federated_efficiency.py` pins every measured process to one CPU core and
  single-threaded math libraries and checks peak RSS against 512 MB. This host has no
  Docker daemon or cgroup access, so the hard limit (`docker run --cpus=1 --memory=512m`
  with the provided `Dockerfile`) was not run here, and no ARM / Raspberry Pi hardware
  was measured.

## 7. Dataset coverage

- **WUSTL-EHMS-2020** contains Spoofing (MitM) and Data Alteration (data injection) but
  **no DDoS**. DDoS results therefore come from ECU-IoHT and CICIoMT2024.
- **ECU-IoHT** contains no data injection class.
- **CICIoMT2024**: only the WiFi and MQTT subsets are on disk; the Bluetooth subset is
  absent. To keep training fast, each of the ~45 DDoS / DoS flood captures is capped at
  15,000 training rows; every other capture (Benign, ARP spoofing, recon, MQTT malformed
  data) is used in full, and all 1,614,182 official test rows are evaluated.
- WUSTL row-level random splits are optimistic: an earlier session-grouped (`Block_ID`)
  split dropped centralized Attack F1 to about 20% (see the earlier results in
  `RESULTS.md`).

## 8. Earlier experiments kept for reference

The earlier modules (`federated_learning/strategy.py` soft voting, `dp_histogram_gbdt.py`,
`secagg.py`, `privacy_sweep.py`, `privacy/`) and their results are kept so the project
history stays reproducible. They are not the system the abstract describes; the abstract
is implemented by `fedlgbm.py` + `flower_app.py`.
