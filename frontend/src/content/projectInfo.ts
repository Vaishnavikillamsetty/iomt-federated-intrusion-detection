/**
 * Plain-language text shown in the dashboard: dataset descriptions, the short
 * forms glossary and the "where is this in the code" list for every page.
 * Kept in one file so the wording stays the same everywhere.
 */

export const PROJECT_TITLE =
  "Federated Learning using LightGBM and Flower Framework for Real-Time Intrusion Detection in IoMT";

export interface DatasetInfo {
  id: "wustl_ehms" | "ecu_ioht" | "ciciomt2024";
  name: string;
  role: "Main dataset" | "Cross-domain validation";
  fullName: string;
  madeBy: string;
  whatItIs: string;
  records: string;
  featuresUsed: number;
  featureKinds: string;
  classes: Array<{ label: string; count: string; abstractAttack?: string }>;
  rawLocation: string;
  loaderFile: string;
  usedFor: string;
}

export const DATASETS: DatasetInfo[] = [
  {
    id: "wustl_ehms",
    name: "WUSTL-EHMS-2020",
    role: "Main dataset",
    fullName: "Washington University in St. Louis, Enhanced Healthcare Monitoring System, 2020",
    madeBy: "Washington University in St. Louis (USA)",
    whatItIs:
      "A real hospital-style test bed. Patient sensors (temperature, SpO2, pulse, blood pressure, heart rate, respiration) send readings through a gateway to a server. Every row is one network flow plus the patient readings that travelled in it. The attacks were run on this network by the researchers.",
    records: "16,318 rows",
    featuresUsed: 31,
    featureKinds: "23 network flow features (packets, bytes, jitter, load, flags) and 8 patient biometric readings",
    classes: [
      { label: "Normal", count: "14,272" },
      { label: "Spoofing (ARP man-in-the-middle)", count: "1,124", abstractAttack: "MitM" },
      { label: "Data Alteration (changed sensor data)", count: "922", abstractAttack: "Data Injection" },
    ],
    rawLocation: "dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv",
    loaderFile: "data/loaders/wustl_ehms.py",
    usedFor:
      "Main training and testing. The Live Traffic Monitor streams this file, and the edge gateway benchmark uses it.",
  },
  {
    id: "ecu_ioht",
    name: "ECU-IoHT",
    role: "Cross-domain validation",
    fullName: "Edith Cowan University, Internet of Health Things dataset",
    madeBy: "Edith Cowan University (Australia)",
    whatItIs:
      "Packet captures from a small healthcare IoT network (Wireshark). Every row is one network packet. It is a different network and a different data format from WUSTL, so it checks that the method still works somewhere else.",
    records: "111,207 packets",
    featuresUsed: 14,
    featureKinds: "Protocol, packet length and TCP / ICMP / ARP flag indicators",
    classes: [
      { label: "No Attack", count: "23,453" },
      { label: "Smurf Attack (ICMP flood)", count: "77,920", abstractAttack: "DDoS" },
      { label: "DoS Attack", count: "639", abstractAttack: "DDoS" },
      { label: "ARP Spoofing", count: "2,359", abstractAttack: "MitM" },
      { label: "Nmap Port Scan", count: "6,836" },
    ],
    rawLocation: "dataset/raw/ECU_IoHT/ECU_IoHT.xlsx",
    loaderFile: "data/loaders/ecu_ioht.py",
    usedFor: "Second test of the same federated method on a different hospital network.",
  },
  {
    id: "ciciomt2024",
    name: "CICIoMT2024",
    role: "Cross-domain validation",
    fullName: "Canadian Institute for Cybersecurity, Internet of Medical Things dataset 2024",
    madeBy: "Canadian Institute for Cybersecurity, University of New Brunswick (Canada)",
    whatItIs:
      "A large, recent benchmark recorded from 40 medical IoT devices. We use the WiFi and MQTT parts (the Bluetooth part is not downloaded). It has many attack types, including DDoS floods, so it covers the attacks WUSTL does not have.",
    records: "8,775,013 rows (we train on 975,408 and test on 1,614,182)",
    featuresUsed: 45,
    featureKinds: "Flow statistics: header length, rates, TCP flag counts, protocol indicators, packet size stats",
    classes: [
      { label: "Benign", count: "230,339" },
      { label: "DDoS / DoS floods", count: "8,388,604", abstractAttack: "DDoS" },
      { label: "Reconnaissance (scans)", count: "131,402" },
      { label: "ARP Spoofing", count: "17,791", abstractAttack: "MitM" },
      { label: "MQTT Malformed Data", count: "6,877", abstractAttack: "Data Injection" },
    ],
    rawLocation: "dataset/raw/CICIoMT2024/wifi and mqtt/attacks/csv/",
    loaderFile: "data/loaders/ciciomt2024.py",
    usedFor: "Third test, and the main source for DDoS results.",
  },
];

export const GLOSSARY: Array<{ short: string; full: string; meaning: string }> = [
  { short: "IoMT", full: "Internet of Medical Things", meaning: "Medical devices and sensors connected to a network." },
  { short: "IDS", full: "Intrusion Detection System", meaning: "Software that watches network traffic and raises an alert when it sees an attack." },
  { short: "FL", full: "Federated Learning", meaning: "Each hospital gateway trains on its own data. Only model updates are shared, never the patient data." },
  { short: "LightGBM", full: "Light Gradient Boosting Machine", meaning: "A fast tree-based machine learning model. It is the detector in this project." },
  { short: "Flower", full: "Flower federated learning framework (flwr)", meaning: "The Python library that runs the server and the gateway clients and moves the updates between them." },
  { short: "SecAgg+", full: "Secure Aggregation (Flower's SecAgg+ protocol)", meaning: "The updates are masked so the server can only see their sum, not any single gateway's update." },
  { short: "DP", full: "Differential Privacy", meaning: "Random noise is added to the updates so no single patient record can be worked out from them." },
  { short: "ε (epsilon)", full: "Privacy budget", meaning: "How much privacy DP gives. Smaller ε means more noise and more privacy. We report ε = 10 as the main setting." },
  { short: "DDoS", full: "Distributed Denial of Service", meaning: "Flooding a device with traffic so it stops working." },
  { short: "MitM", full: "Man-in-the-Middle", meaning: "An attacker sits between two devices and reads or changes their traffic (for example ARP spoofing)." },
  { short: "Data Injection", full: "Data injection / data alteration", meaning: "Fake or changed sensor values are sent to the server." },
  { short: "IID / Non-IID", full: "Independent and identically distributed", meaning: "IID: every gateway gets a similar mix of data. Non-IID: gateways get very different mixes, which is harder." },
  { short: "F1", full: "F1 score", meaning: "One number that balances missed attacks and false alarms. 100% is perfect." },
  { short: "ROC-AUC", full: "Area under the ROC curve", meaning: "How well the model separates attack from normal over all thresholds. 1.0 is perfect, 0.5 is guessing." },
  { short: "FPR / FNR", full: "False positive rate / false negative rate", meaning: "FPR: normal traffic wrongly flagged. FNR: attacks that were missed." },
  { short: "RBAC / JWT", full: "Role-based access control / JSON Web Token", meaning: "How the login works: each user has a role (admin, analyst, viewer) and a signed token." },
];

export interface CodeLocation {
  what: string;
  file: string;
}

export const CODE_MAP: Record<string, CodeLocation[]> = {
  overview: [
    { what: "This page", file: "frontend/src/pages/OverviewPage.tsx" },
    { what: "Dataset and short-form text", file: "frontend/src/content/projectInfo.ts" },
    { what: "API for the results (GET /metrics/federated, /metrics/datasets)", file: "backend/routes/metrics.py" },
    { what: "Reads the result files", file: "backend/services/metrics_service.py" },
    { what: "Result numbers shown here", file: "results/metrics/fedlgbm/summary.json" },
  ],
  replay: [
    { what: "This page", file: "frontend/src/pages/ReplayPage.tsx" },
    { what: "API (POST /replay/start, /replay/stop, GET /replay/status, /events, /alerts)", file: "backend/routes/replay.py" },
    { what: "Streams the CSV in steps and makes alerts", file: "backend/services/replay_service.py" },
    { what: "Runs one prediction at a time", file: "backend/services/inference_coordinator.py" },
    { what: "Loads the trained models", file: "backend/services/model_service.py" },
    { what: "Model used by default (federated LightGBM, ε = 10)", file: "models/fedlgbm/wustl_ehms/binary/iid/eps10_seed42.txt" },
    { what: "Traffic file being streamed", file: "dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv" },
  ],
  predict: [
    { what: "This page", file: "frontend/src/pages/PredictPage.tsx" },
    { what: "API (POST /predict, POST /predict/batch)", file: "backend/routes/predictions.py" },
    { what: "Checks the input fields", file: "backend/schemas/prediction.py" },
    { what: "Cleans and scales the input", file: "backend/services/preprocessing_service.py" },
    { what: "Loads models and predicts", file: "backend/services/model_service.py" },
    { what: "Federated LightGBM model files", file: "models/fedlgbm/<dataset>/<binary|multiclass>/iid/" },
  ],
  privacy: [
    { what: "This page", file: "frontend/src/pages/PrivacyPage.tsx" },
    { what: "Federated results table", file: "frontend/src/components/FederatedLightGBMPanel.tsx" },
    { what: "Flower server, gateway clients and SecAgg+", file: "federated_learning/flower_app.py" },
    { what: "LightGBM tree building from histograms, DP noise and ε calculation", file: "federated_learning/fedlgbm.py" },
    { what: "Loads the three datasets and splits them between gateways", file: "federated_learning/fl_data.py" },
    { what: "Runs all training experiments", file: "federated_learning/run_experiments.py" },
    { what: "Full result tables", file: "results/FEDERATED_RESULTS.md" },
  ],
  results: [
    { what: "This page", file: "frontend/src/pages/ResultsPage.tsx" },
    { what: "Earlier centralized and one-round federated models", file: "federated_learning/server.py, federated_learning/client.py" },
    { what: "Three-dataset comparison", file: "federated_learning/multi_dataset.py" },
    { what: "Memory and speed benchmark", file: "benchmarks/model_efficiency.py, benchmarks/edge_profile.py" },
    { what: "Edge gateway benchmark for the federated LightGBM", file: "benchmarks/federated_efficiency.py" },
    { what: "Result files", file: "results/metrics/" },
  ],
  system: [
    { what: "This page", file: "frontend/src/pages/SystemPage.tsx" },
    { what: "API (GET /monitoring/system, GET /health)", file: "backend/routes/monitoring.py, backend/routes/health.py" },
    { what: "Reads CPU and memory", file: "backend/services/system_service.py" },
    { what: "Login, roles and tokens", file: "backend/services/auth.py, backend/routes/auth.py" },
  ],
};
