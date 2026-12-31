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
  /** How training and test records are kept apart. */
  testMethod: string;
  /** The six features that the main model uses most (LightGBM gain), with a readable name. */
  keyFeatures: ReadonlyArray<{ name: string; label: string }>;
}

export const DATASETS: readonly DatasetInfo[] = [
  {
    id: "wustl_ehms",
    name: "WUSTL-EHMS-2020",
    color: "var(--data-wustl)",
    features: 31,
    about: "Main dataset. Network flows together with patient readings such as heart rate.",
    recordedFrom: "Medical sensor test bed, Washington University in St. Louis",
    testMethod: "A whole attack burst is only in training or only in the test.",
    keyFeatures: [
      { name: "DstLoad", label: "Load to the device (bits/s)" },
      { name: "DIntPkt", label: "Time between device packets (ms)" },
      { name: "SrcJitter", label: "Source jitter (ms)" },
      { name: "DstJitter", label: "Device jitter (ms)" },
      { name: "Load", label: "Total load (bits/s)" },
      { name: "Temp", label: "Patient temperature (°C)" },
    ],
  },
  {
    id: "ecu_ioht",
    name: "ECU-IoHT",
    color: "var(--data-ecu)",
    features: 14,
    about: "Single network packets of a health monitoring kit under attack.",
    recordedFrom: "Healthcare kit test bed, Edith Cowan University",
    testMethod: "A whole 30-second window is only in training or only in the test.",
    keyFeatures: [
      { name: "Length", label: "Packet length (bytes)" },
      { name: "Protocol", label: "Protocol" },
      { name: "has_tcp_fin", label: "TCP FIN flag (0 or 1)" },
      { name: "has_tcp_psh", label: "TCP PSH flag (0 or 1)" },
      { name: "has_icmp_req", label: "Ping request (0 or 1)" },
      { name: "has_arp_is_at", label: "ARP reply (0 or 1)" },
    ],
  },
  {
    id: "ciciomt2024",
    name: "CICIoMT2024",
    color: "var(--data-cic)",
    features: 45,
    about: "WiFi and MQTT traffic of many medical devices with 18 kinds of attack.",
    recordedFrom: "Device test bed, Canadian Institute for Cybersecurity",
    testMethod: "The dataset authors recorded separate files for training and test.",
    keyFeatures: [
      { name: "Radius", label: "Spread of packet sizes (Radius)" },
      { name: "AVG", label: "Average packet size" },
      { name: "Srate", label: "Packets sent per second" },
      { name: "Magnitue", label: "Packet size magnitude" },
      { name: "Min", label: "Smallest packet" },
      { name: "rst_count", label: "Connection resets" },
    ],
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

/** Below this share an attack type gets a warning on the page. */
const LOW_DETECTION = 0.5;

export function isWeak(detectionRate: number): boolean {
  return detectionRate < LOW_DETECTION;
}

/** WHY WUSTL spoofing is weak. Several fixes were tried and did not help, so the page explains it. */
export const SPOOFING_REASON =
  "Spoofed records look almost like normal traffic. Most stay hidden even without privacy noise, so this is a known limit.";
