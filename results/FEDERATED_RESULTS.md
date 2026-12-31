# Results

Written by `python federated_learning/report.py` from the saved result files. Do not edit by hand.

- Three gateways train one LightGBM model per dataset with Flower. SecAgg+ hides the sums of each gateway.
- ε (epsilon) is the privacy level: a smaller value means more noise. δ is 1e-5.
- The noise is random, so every main score is an average of several runs.
- WUSTL: a whole attack burst is only in training or only in the test. 5 test parts, each repeated 3 times
  with noise and once without. This test calls the gateways directly, without Flower and SecAgg+. SecAgg+
  only hides the sums, it does not change the total.
- ECU-IoHT and CICIoMT2024: 3 runs at ε = 10, one run at the other levels.

## 1. Main results (Normal or Attack, ε = 10)

| Dataset | Attack F1 (average) | Lowest to highest run | Runs | Accuracy | Precision | Recall | ROC-AUC | False alarms |
|---|---|---|---|---|---|---|---|---|
| WUSTL-EHMS-2020 | **62.1%** | 55.8% to 74.2% | 15 | 92.9% | 94.9% | 46.3% | 0.841 | 0.34% |
| ECU-IoHT | **99.8%** | 99.7% to 99.9% | 3 | 99.7% | 99.9% | 99.8% | 0.999 | 0.56% |
| CICIoMT2024 (MQTT + WiFi) | **99.8%** | 99.8% to 99.8% | 3 | 99.6% | 99.8% | 99.8% | 1.000 | 7.78% |

## 2. Attacks of the abstract

Share of the test records of each attack that the main model finds.

| Attack | WUSTL-EHMS-2020 | ECU-IoHT | CICIoMT2024 (MQTT + WiFi) |
|---|---|---|---|
| DDoS | not in this dataset | 99.7% of 15,169 | 99.9% of 1,545,408 |
| Data Injection | 97.1% of 922 | not in this dataset | 58.2% of 1,747 |
| Man-in-the-Middle (MitM) | 5.2% of 1,124 | 100.0% of 572 | 74.0% of 1,744 |

Every attack type:

| Dataset | Attack type | Test records | Found |
|---|---|---|---|
| WUSTL-EHMS-2020 | Spoofing | 1,124 | 5.2% |
| WUSTL-EHMS-2020 | Data Alteration | 922 | 97.1% |
| ECU-IoHT | Smurf Attack | 15,101 | 99.7% |
| ECU-IoHT | ARP Spoofing | 572 | 100.0% |
| ECU-IoHT | DoS Attack | 68 | 100.0% |
| ECU-IoHT | Nmap Port Scan | 1,076 | 100.0% |
| CICIoMT2024 (MQTT + WiFi) | Recon-VulScan | 1,034 | 49.3% |
| CICIoMT2024 (MQTT + WiFi) | MQTT-Malformed_Data | 1,747 | 58.2% |
| CICIoMT2024 (MQTT + WiFi) | Recon-Ping_Sweep | 186 | 63.1% |
| CICIoMT2024 (MQTT + WiFi) | ARP_Spoofing | 1,744 | 74.0% |
| CICIoMT2024 (MQTT + WiFi) | Recon-OS_Scan | 3,834 | 87.7% |
| CICIoMT2024 (MQTT + WiFi) | Recon-Port_Scan | 22,622 | 99.0% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DoS-ICMP | 98,432 | 99.8% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DDoS-SYN | 172,397 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DDoS-TCP | 182,598 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | MQTT-DDoS-Publish_Flood | 8,416 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DDoS-ICMP | 349,699 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | MQTT-DoS-Publish_Flood | 8,505 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DDoS-UDP | 362,070 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DoS-UDP | 137,553 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DoS-TCP | 82,096 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | TCP_IP-DoS-SYN | 98,595 | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | MQTT-DDoS-Connect_Flood | 41,916 | 100.0% |
| CICIoMT2024 (MQTT + WiFi) | MQTT-DoS-Connect_Flood | 3,131 | 100.0% |

## 3. What privacy costs

Attack F1: Normal or Attack. Macro F1: naming the attack type, where every type counts the same.
The mix says whether every gateway has the same share of each attack.

| Dataset | Gateways | Score | ε = 1 | ε = 5 | ε = 10 | no noise |
|---|---|---|---|---|---|---|
| WUSTL-EHMS-2020 | same mix (IID) | Attack F1 | 39.5% | 60.6% | 62.1% | 57.8% |
| WUSTL-EHMS-2020 | same mix (IID) | Macro F1 | 52.2% | 62.7% | 66.0% | 67.8% |
| WUSTL-EHMS-2020 | different mix (non-IID) | Attack F1 | 25.3% | 59.3% | 61.7% | 58.0% |
| WUSTL-EHMS-2020 | different mix (non-IID) | Macro F1 | 53.7% | 60.9% | 66.0% | 67.8% |
| ECU-IoHT | same mix (IID) | Attack F1 | 96.7% | 99.7% | 99.8% | 97.0% |
| ECU-IoHT | same mix (IID) | Macro F1 | 88.2% | 98.9% | 99.3% | 100.0% |
| ECU-IoHT | different mix (non-IID) | Attack F1 | 96.7% | 99.7% | 99.9% | 97.0% |
| ECU-IoHT | different mix (non-IID) | Macro F1 | 73.5% | 99.2% | 99.2% | 100.0% |
| CICIoMT2024 (MQTT + WiFi) | same mix (IID) | Attack F1 | 99.8% | 99.8% | 99.8% | 99.9% |
| CICIoMT2024 (MQTT + WiFi) | same mix (IID) | Macro F1 | 64.4% | 78.0% | 78.5% | 85.8% |
| CICIoMT2024 (MQTT + WiFi) | different mix (non-IID) | Attack F1 | 99.8% | 99.8% | 99.8% | 99.8% |
| CICIoMT2024 (MQTT + WiFi) | different mix (non-IID) | Macro F1 | 65.7% | 75.8% | 80.2% | 84.7% |

## 4. Three ways to train (Attack F1)

| Dataset | All data in one place | Federated | Federated with noise (ε = 10) |
|---|---|---|---|
| WUSTL-EHMS-2020 | 52.4% | 57.8% | 62.1% |
| ECU-IoHT | 97.0% | 97.0% | 99.8% |
| CICIoMT2024 (MQTT + WiFi) | 99.9% | 99.9% | 99.8% |

On WUSTL the noisy model is better than the other two. Without noise the trees learn more details
of the training bursts, and these details do not repeat in new bursts.

## 5. Size and speed

One gateway, one processor core, memory limit 512 MB. All methods are trained by three gateways.
There is no score here, because this test trains its own models only to measure them.

| Dataset | Method | Model size | Time for one record | Training memory | Training time | Upload | Fits 512 MB |
|---|---|---|---|---|---|---|---|
| WUSTL-EHMS-2020 | FedLGBM (SecAgg+ + DP eps=10) | 44 KB | 0.02 ms | 31.6 MB | 0.15 s | 7860 KB | yes |
| WUSTL-EHMS-2020 | FedLGBM (SecAgg+, no DP) | 128 KB | 0.02 ms | 84.2 MB | 0.82 s | 178448 KB | yes |
| WUSTL-EHMS-2020 | Fed-XGBoost | 1883 KB | 1.03 ms | 13.9 MB | 0.46 s | 628 KB | yes |
| WUSTL-EHMS-2020 | Fed-RandomForest | 40707 KB | 20.15 ms | 31.7 MB | 2.33 s | 13569 KB | yes |
| WUSTL-EHMS-2020 | Fed-ExtraTrees | 119114 KB | 21.65 ms | 88.4 MB | 1.00 s | 39705 KB | yes |
| WUSTL-EHMS-2020 | Fed-DecisionTree | 143 KB | 0.23 ms | 1.5 MB | 0.07 s | 48 KB | yes |
| ECU-IoHT | FedLGBM (SecAgg+ + DP eps=10) | 39 KB | 0.02 ms | 110.6 MB | 0.60 s | 3362 KB | yes |
| ECU-IoHT | FedLGBM (SecAgg+, no DP) | 36 KB | 0.02 ms | 256.6 MB | 3.01 s | 20805 KB | yes |
| ECU-IoHT | Fed-XGBoost | 930 KB | 0.47 ms | 8.2 MB | 0.54 s | 310 KB | yes |
| ECU-IoHT | Fed-RandomForest | 3349 KB | 16.92 ms | 3.1 MB | 1.01 s | 1116 KB | yes |
| ECU-IoHT | Fed-ExtraTrees | 4859 KB | 17.68 ms | 3.7 MB | 1.02 s | 1620 KB | yes |
| ECU-IoHT | Fed-DecisionTree | 10 KB | 0.11 ms | 2.0 MB | 0.02 s | 3 KB | yes |
| CICIoMT2024 (MQTT + WiFi) | FedLGBM (SecAgg+ + DP eps=10) | 45 KB | 0.02 ms | 3138.8 MB | 11.14 s | 22164 KB | no |
| CICIoMT2024 (MQTT + WiFi) | FedLGBM (SecAgg+, no DP) | 257 KB | 0.02 ms | 7804.6 MB | 81.05 s | 304084 KB | no |
| CICIoMT2024 (MQTT + WiFi) | Fed-XGBoost | 2217 KB | 0.57 ms | 119.2 MB | 12.01 s | 739 KB | no |
| CICIoMT2024 (MQTT + WiFi) | Fed-RandomForest | 288073 KB | 16.67 ms | 225.1 MB | 122.17 s | 96024 KB | no |
| CICIoMT2024 (MQTT + WiFi) | Fed-ExtraTrees | 934871 KB | 20.47 ms | 673.1 MB | 48.08 s | 311624 KB | no |
| CICIoMT2024 (MQTT + WiFi) | Fed-DecisionTree | 789 KB | 0.21 ms | 71.5 MB | 6.01 s | 263 KB | no |

## 6. Single runs with Flower and SecAgg+

These are the runs that made the saved models of the website.
For WUSTL they use the **easier row split**: records of one attack burst can be in training and in the
test, so the score looks better than it is. Do not use these WUSTL rows as the result of the project.

| Dataset | Question | Gateways | Privacy | SecAgg+ | Seed | Accuracy | F1 | ROC-AUC | Model size |
|---|---|---|---|---|---|---|---|---|---|
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 1 | on | 42 | 88.9% | 20.9% | 0.716 | 41 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 5 | on | 42 | 92.9% | 60.6% | 0.789 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 10 | on | 42 | 92.6% | 59.9% | 0.859 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 10 | off | 42 | 92.9% | 60.9% | 0.839 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 10 | on | 43 | 92.8% | 61.0% | 0.839 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | ε = 10 | on | 44 | 92.9% | 61.1% | 0.844 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | same mix (IID) | no noise | on | 42 | 96.5% | 84.5% | 0.984 | 130 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | different mix (non-IID) | ε = 1 | on | 42 | 92.7% | 60.6% | 0.768 | 41 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | different mix (non-IID) | ε = 5 | on | 42 | 92.5% | 60.4% | 0.835 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | different mix (non-IID) | ε = 10 | on | 42 | 92.7% | 60.2% | 0.851 | 44 KB |
| WUSTL-EHMS-2020 (row split) | Normal or Attack | different mix (non-IID) | no noise | on | 42 | 96.5% | 84.5% | 0.985 | 124 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 1 | on | 42 | 87.7% | 57.0% | 0.693 | 123 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 5 | on | 42 | 89.7% | 64.9% | 0.852 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 10 | on | 42 | 89.2% | 66.3% | 0.846 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 10 | off | 42 | 90.6% | 66.6% | 0.837 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 10 | on | 43 | 90.5% | 67.7% | 0.845 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | ε = 10 | on | 44 | 91.6% | 65.6% | 0.855 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | same mix (IID) | no noise | on | 42 | 96.1% | 89.7% | 0.986 | 269 KB |
| WUSTL-EHMS-2020 (row split) | attack type | different mix (non-IID) | ε = 1 | on | 42 | 86.6% | 56.0% | 0.707 | 122 KB |
| WUSTL-EHMS-2020 (row split) | attack type | different mix (non-IID) | ε = 5 | on | 42 | 86.9% | 66.2% | 0.843 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | different mix (non-IID) | ε = 10 | on | 42 | 88.8% | 66.4% | 0.836 | 132 KB |
| WUSTL-EHMS-2020 (row split) | attack type | different mix (non-IID) | no noise | on | 42 | 96.3% | 90.3% | 0.987 | 272 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 1 | on | 42 | 94.1% | 96.7% | 0.996 | 40 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 5 | on | 42 | 99.5% | 99.7% | 1.000 | 43 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 10 | on | 42 | 99.8% | 99.9% | 0.999 | 42 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 10 | off | 42 | 99.8% | 99.9% | 1.000 | 36 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 10 | on | 43 | 99.6% | 99.7% | 0.999 | 34 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | ε = 10 | on | 44 | 99.8% | 99.9% | 1.000 | 41 KB |
| ECU-IoHT | Normal or Attack | same mix (IID) | no noise | on | 42 | 94.7% | 97.0% | 0.997 | 36 KB |
| ECU-IoHT | Normal or Attack | different mix (non-IID) | ε = 1 | on | 42 | 94.2% | 96.7% | 0.984 | 40 KB |
| ECU-IoHT | Normal or Attack | different mix (non-IID) | ε = 5 | on | 42 | 99.4% | 99.7% | 0.999 | 43 KB |
| ECU-IoHT | Normal or Attack | different mix (non-IID) | ε = 10 | on | 42 | 99.8% | 99.9% | 1.000 | 40 KB |
| ECU-IoHT | Normal or Attack | different mix (non-IID) | no noise | on | 42 | 94.7% | 97.0% | 0.997 | 36 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 1 | on | 42 | 93.2% | 88.2% | 0.993 | 199 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 5 | on | 42 | 99.4% | 98.9% | 1.000 | 215 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 10 | on | 42 | 99.6% | 99.2% | 1.000 | 217 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 10 | off | 42 | 99.8% | 99.8% | 1.000 | 201 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 10 | on | 43 | 99.4% | 98.9% | 1.000 | 168 KB |
| ECU-IoHT | attack type | same mix (IID) | ε = 10 | on | 44 | 99.8% | 99.8% | 1.000 | 211 KB |
| ECU-IoHT | attack type | same mix (IID) | no noise | on | 42 | 100.0% | 100.0% | 1.000 | 69 KB |
| ECU-IoHT | attack type | different mix (non-IID) | ε = 1 | on | 42 | 93.8% | 73.5% | 0.995 | 202 KB |
| ECU-IoHT | attack type | different mix (non-IID) | ε = 5 | on | 42 | 99.6% | 99.2% | 1.000 | 214 KB |
| ECU-IoHT | attack type | different mix (non-IID) | ε = 10 | on | 42 | 99.6% | 99.2% | 1.000 | 169 KB |
| ECU-IoHT | attack type | different mix (non-IID) | no noise | on | 42 | 100.0% | 100.0% | 1.000 | 70 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 1 | on | 42 | 99.5% | 99.8% | 0.999 | 43 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 5 | on | 42 | 99.7% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 10 | on | 42 | 99.7% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 10 | off | 42 | 99.7% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 10 | on | 43 | 99.6% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | ε = 10 | on | 44 | 99.6% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | same mix (IID) | no noise | on | 42 | 99.7% | 99.9% | 1.000 | 256 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | different mix (non-IID) | ε = 1 | on | 42 | 99.7% | 99.8% | 0.999 | 43 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | different mix (non-IID) | ε = 5 | on | 42 | 99.7% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | different mix (non-IID) | ε = 10 | on | 42 | 99.6% | 99.8% | 1.000 | 45 KB |
| CICIoMT2024 (MQTT + WiFi) | Normal or Attack | different mix (non-IID) | no noise | on | 42 | 99.7% | 99.8% | 1.000 | 268 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 1 | on | 42 | 99.1% | 64.4% | 0.993 | 210 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 5 | on | 42 | 99.5% | 78.0% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 10 | on | 42 | 99.6% | 79.2% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 10 | off | 42 | 99.6% | 81.7% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 10 | on | 43 | 99.5% | 77.9% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | ε = 10 | on | 44 | 99.5% | 78.5% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | same mix (IID) | no noise | on | 42 | 99.7% | 85.8% | 1.000 | 844 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | different mix (non-IID) | ε = 1 | on | 42 | 99.2% | 65.7% | 0.995 | 211 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | different mix (non-IID) | ε = 5 | on | 42 | 99.5% | 75.8% | 0.999 | 222 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | different mix (non-IID) | ε = 10 | on | 42 | 99.6% | 80.2% | 0.999 | 221 KB |
| CICIoMT2024 (MQTT + WiFi) | attack type | different mix (non-IID) | no noise | on | 42 | 99.7% | 84.7% | 1.000 | 853 KB |
