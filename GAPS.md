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
  `federated_learning/privacy_noise.py`; tested in `tests/test_fedlgbm.py`).
- **Noise is split across clients:** each client adds σ/√K of the noise, so the sum the
  server sees carries the full σ. This holds if all K clients add their share honestly. If
  t clients collude with the server and reveal their noise, the remaining noise variance
  shrinks by (K − t)/K.
- **Noise source:** each gateway takes its noise from the operating system's randomness, so
  nobody can recreate it. Before the December 2026 review it came from a seed stored in this
  repository, which would have let a reader subtract it. The generator is NumPy's PCG64 seeded
  from the operating system. It is good for simulation, but a real deployment should use a
  cryptographic generator. Seeds 43 and 44 now only change the client
  partition and the feature order; the noise differs in every run.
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

- **WUSTL-EHMS-2020:** on the main test the model with noise (62.1% Attack F1) is not worse than without
  noise (57.8%) or with all data in one place (52.4%). The model without noise has more and deeper trees.
  They learn details of the training bursts that do not repeat, and they raise more false alarms (3.3% of
  normal records, against 0.3%). This is one small dataset, so do not claim that noise improves detection
  in general.
- **CICIoMT2024:** noise lowers the macro F1 for naming the attack type from 85.8% to 78.5%.
- ε = 1 is too strict for WUSTL-EHMS-2020 (Attack F1 is 39.5% on average, single runs are between 0% and 72.1%). The larger datasets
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
- **WUSTL: the main test keeps whole attack bursts apart** (5 test parts,
  `federated_learning/grouped_evaluation.py`). An easier random row split puts rows of one burst into
  training and testing. It gives 59.9% at ε = 10 and 84.5% without DP, but these scores are too
  optimistic, so they are only in section 6 of the results file. The saved models of the website were
  trained with the row split, and the replay page plays its test rows.
- **The main test does not use Flower and SecAgg+.** It calls the same gateway and server code directly,
  because 205 trainings with SecAgg+ would take many hours. SecAgg+ hides the sums and does not change the total.
- **WUSTL Spoofing (MitM) is not detected reliably:** 5.2% at ε = 10, 10.7% without DP and 12.7% with all
  data in one place.
- **Higher weights or a lower alert threshold do not fix WUSTL Spoofing at ε = 10.** On a
  validation part of the training data, a setting that found 46% of the spoofing records also
  raised a false alarm on 24% of normal records, so the settings were left as they were.

## 8. Earlier experiments

The first experiments (the first soft-voting and privacy trials) are no longer part of the code. Their results are in
`docs/archive/old_results/` and their code is in the Git history (commit `7f629d6`). Soft voting and
training with all data in one place are still here for comparison (`federated_learning/multi_dataset.py`).
