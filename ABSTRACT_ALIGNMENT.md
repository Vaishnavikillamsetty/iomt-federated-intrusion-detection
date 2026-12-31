# Abstract → implementation map (`ABSTRACT_ALIGNMENT.md`)

The abstract (`Federated Learning using LightGBM and Flower Framework for Real-Time
Intrusion Detection in IoMT`) is the fixed specification. This file maps every claim in it
to the code that implements it and the saved result that backs it. All numbers come from
`results/FEDERATED_RESULTS.md` (generated from `results/metrics/fedlgbm/` and
`results/federated_efficiency.json`). Limits are listed in `GAPS.md`.

Headline setting: 3 Flower clients, Flower SecAgg+, (ε = 10, δ = 1e-5) record-level
differential privacy, IID partition. Scores are averages: 15 runs for WUSTL (5 test parts with whole
attack bursts kept apart, 3 repeats each) and 3 runs for each of the other two datasets.

---

| # | Abstract claim | Implemented in | Evidence |
|---|---|---|---|
| 1 | *"privacy preserving intrusion detection system combining LightGBM local models with the open-source Flower (flwr) federated framework"* | `federated_learning/flower_app.py`: Flower `ServerApp` + one `ClientApp` per gateway, run by Flower's simulation engine (`flwr.simulation.run_simulation`). `federated_learning/fedlgbm.py`: the LightGBM boosting algorithm. The trained model is a standard LightGBM model file (`models/fedlgbm/…/*.txt`) loaded with `lightgbm.Booster`. | 54 Flower runs in `results/metrics/fedlgbm/runs/`. `tests/test_fedlgbm.py` checks that the exported LightGBM model gives exactly the scores the clients computed. |
| 2 | *"trains LightGBM classifiers locally on node telemetry"* | `ClientTrainer` in `gateway_trainer.py`: each client keeps its own records, loads the current global LightGBM model, scores its telemetry locally (`sync_global_model`) and computes the LightGBM loss gradients / hessians for every local record. | Raw records never leave `ClientTrainer`; only the arrays below are returned by `IoMTGatewayClient.fit`. |
| 3 | *"sharing only model weight adjustments"* | The only arrays a client sends are (a) one-time bin-boundary counts and (b) per-level gradient / hessian histograms: the sums from which the server picks splits and computes leaf weights (`TreeGrower.apply_level`). | `IoMTGatewayClient.fit` returns one array per round and nothing else. |
| 4 | *"via Secure Aggregation"* | Flower's SecAgg+ protocol: `SecAggPlusWorkflow` on the server, `secaggplus_mod` on every client (`flower_app.build_server_app` / `build_client_app`). The server only receives the sum over clients. | Every run's `meta.secure_aggregation`. SecAgg on vs. off gives the same accuracy (section 6 of the results file); it costs about 2.5× wall-clock time. |
| 5 | *"and Differential Privacy"* | Per-record L2 clipping + Gaussian noise on every client release; noise calibrated with Opacus' RDP accountant over all releases of a run (`calibrate_noise`). | Achieved ε ≤ target in every run (`meta.differential_privacy`), unit-tested in `tests/test_fedlgbm.py`. ε ∈ {1, 5, 10} and no-DP are all reported. |
| 6 | *"Designed specifically for resource-constrained edge gateways"* / *"ultra-lightweight"* | Small global model, single-threaded client, edge benchmark pinned to 1 CPU core with a 512 MB budget (`benchmarks/federated_efficiency.py`, `Dockerfile`). | Headline model: 44 KB on disk, 1.5 MB RAM to load, 0.019 ms per record, client peak memory well under 512 MB. |
| 7 | *"primary evaluation on the WUSTL-EHMS-2020 dataset"* | `federated_learning/grouped_evaluation.py` (whole attack bursts kept apart). It uses the same gateway and server code as `flower_app.py`, called directly. | WUSTL binary: 62.1% Attack F1 / 0.841 ROC-AUC at ε = 10 (runs from 55.8% to 74.2%); 57.8% without DP; 52.4% with all data in one place. Multiclass macro F1: 66.0% at ε = 10, 67.8% without DP. |
| 8 | *"cross-domain validation conducted on the multi-protocol ECU-IoHT and CICIoMT2024 datasets"* | Same pipeline on ECU-IoHT (time-window split) and CICIoMT2024 WiFi + MQTT (official capture-disjoint split, all 1,614,182 test rows). | ECU-IoHT binary 99.8% Attack F1 at ε = 10, multiclass 99.3% macro F1. CICIoMT2024 binary 99.8% Attack F1 at ε = 10, multiclass 78.5% macro F1 (85.8% without DP). |
| 9 | *"the LightGBM Flower integration significantly lowers memory overhead and execution latency compared to standard tree-based models"* | `benchmarks/federated_efficiency.py`: same 3 clients, same 1-core limit; standard tree models (XGBoost, RandomForest, ExtraTrees, DecisionTree) federated the usual way (each client trains and uploads a full model, server soft-votes). | Detection on the gateway: **0.019 ms per record** vs. 0.23 ms (DecisionTree), 1.03 ms (XGBoost), 20–22 ms (RandomForest / ExtraTrees); **1.5 MB RAM to load** vs. 9.4 MB (XGBoost), 69 MB (RandomForest), 162 MB (ExtraTrees). Client training: 0.15 s compute vs. 0.46 s (XGBoost), 1.0 s (ExtraTrees), 2.3 s (RandomForest). See the honest exceptions below. |
| 10 | *"effectively classifying complex attack vectors such as DDoS, Data Injection, and Man-in-the-Middle (MitM)"* | Per-attack detection rates (`run_experiments.ABSTRACT_ATTACKS`, mapped to each dataset's real labels in `data/LABEL_MAP.md`). | At ε = 10: DDoS 99.7% (ECU-IoHT) and 99.9% (CICIoMT2024); Data Injection 97.1% (WUSTL) and 58.2% (CICIoMT2024); MitM 100% (ECU-IoHT), 74.0% (CICIoMT2024), 5.2% (WUSTL). Without DP: MitM 10.7% (WUSTL), 77.8% (CICIoMT2024). |
| 11 | *"real time threat detection"* | FastAPI `/predict` and the replay engine serve the federated models (`backend/services/model_service.py`, IDs `*__fedlgbm_secagg_dp` and `*__fedlgbm_secagg`); the dashboard's Prediction Lab and Replay pages can select them. | 0.019 ms model latency per record on 1 core. |
| 12 | *"adaptable, low-latency, and privacy-compliant security framework"* | Privacy level is one setting (`--epsilons`), datasets and partitions are switchable, IID and non-IID both run. | "Privacy-compliant" here means the technical controls above (no raw data sharing, SecAgg+, formal DP). No legal / regulatory certification was done. |

---

## Where the results are weaker than the abstract's wording

These are measured results, not changes to the abstract:

1. **Memory during training.** On the client during training, XGBoost (13.9 MB) and a
   single DecisionTree (1.5 MB) use less extra memory than the federated LightGBM client
   (31.6 MB at ε = 10). The memory and latency advantage is clearest for the deployed
   detector on the gateway (claim 9).
2. **Communication.** The histogram protocol needs many rounds, so a client uploads more
   (7.9 MB at ε = 10 on WUSTL) than a client that uploads one XGBoost model (0.6 MB).
3. **MitM on WUSTL-EHMS-2020.** The main model finds only 5.2% of the spoofing records. Without DP it is
   10.7%, and with all data in one place 12.7%. So the noise is not the main reason: spoofed records look
   almost like normal traffic, and what a model learns from one attack burst does not repeat in the next.
   MitM is detected well on ECU-IoHT and CICIoMT2024.
4. **Data Injection on CICIoMT2024 under DP** is 58.2% at ε = 10 (80.6% without DP).
5. **ε = 1** is too strict for WUSTL-EHMS-2020: Attack F1 is 39.5% on average and between 0% and 72.1% in
   single runs.

## How to reproduce

```bash
python tasks.py prepare-data     # cache the three datasets
python tasks.py federated        # all 54 Flower runs (about 3 hours on 4 cores)
python tasks.py wustl-test       # main WUSTL test
python tasks.py fed-benchmark    # edge benchmark (1 core)
python tasks.py report
```
