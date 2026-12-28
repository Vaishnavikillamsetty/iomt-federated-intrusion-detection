import type { DatasetId } from "./api/types";

/**
 * PURPOSE: Names, colours and short descriptions of the three datasets.
 * WHY:     Every page reads them from here, so a dataset looks the same everywhere.
 */
export interface DatasetInfo {
  id: DatasetId;
  name: string;
  color: string;
  /** Number of features in one record. */
  features: number;
  about: string;
  recordedFrom: string;
}

export const DATASETS: readonly DatasetInfo[] = [
  {
    id: "wustl_ehms",
    name: "WUSTL-EHMS-2020",
    color: "var(--data-wustl)",
    features: 31,
    about: "Main dataset. Network flows together with patient readings such as heart rate.",
    recordedFrom: "Medical sensor test bed, Washington University in St. Louis",
  },
  {
    id: "ecu_ioht",
    name: "ECU-IoHT",
    color: "var(--data-ecu)",
    features: 14,
    about: "Single network packets of a health monitoring kit under attack.",
    recordedFrom: "Healthcare kit test bed, Edith Cowan University",
  },
  {
    id: "ciciomt2024",
    name: "CICIoMT2024",
    color: "var(--data-cic)",
    features: 45,
    about: "WiFi and MQTT traffic of many medical devices with 18 kinds of attack.",
    recordedFrom: "Device test bed, Canadian Institute for Cybersecurity",
  },
];

export function datasetInfo(id: string): DatasetInfo {
  return DATASETS.find((dataset) => dataset.id === id) ?? DATASETS[0];
}

const ATTACK_NAMES: Record<string, string> = {
  Benign: "Normal",
  "No Attack": "Normal",
  DDoS_DoS: "DDoS or DoS flood",
  MitM_Spoofing: "Spoofing (man in the middle)",
  Recon: "Reconnaissance (scanning)",
  Data_Alteration_Injection: "Data alteration (injection)",
  Spoofing: "Spoofing (man in the middle)",
  "ARP Spoofing": "ARP spoofing (man in the middle)",
  ARP_Spoofing: "ARP spoofing (man in the middle)",
  "Recon-VulScan": "Vulnerability scan",
  "Smurf Attack": "Smurf flood",
  "DoS Attack": "DoS flood",
  "Nmap Port Scan": "Port scan (Nmap)",
  "MQTT-Malformed_Data": "MQTT malformed data (injection)",
  "Data Alteration": "Data alteration (injection)",
};

/** Turns a label of the dataset files, such as "TCP_IP-DDoS-ICMP", into readable text. */
export function attackName(label: string): string {
  return ATTACK_NAMES[label] ?? label.replace("TCP_IP-", "").replace(/[_-]/g, " ");
}
