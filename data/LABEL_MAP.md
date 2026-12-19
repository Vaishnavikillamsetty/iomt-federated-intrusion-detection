# IoMT Intrusion Detection — Multi-Dataset Label & Family Mapping

This document maps the **exact real labels** present on disk in each dataset to unified security attack families without fabricating absent classes or forcing one dataset's feature schema onto another.

---

## 1. Unified Attack Family Taxonomy

| Attack Family | Threat Semantics | Supported By |
| --- | --- | --- |
| `Normal` | Benign baseline network/telemetry traffic | `WUSTL-EHMS-2020`, `ECU-IoHT`, `CICIoMT2024` |
| `DDoS_DoS` | Volumetric flooding & denial-of-service (`DDoS`, `DoS`, `Smurf`) | `ECU-IoHT`, `CICIoMT2024` (**absent in WUSTL**) |
| `Data_Alteration_Injection` | Payload/telemetry tampering or malformed protocol injection | `WUSTL-EHMS-2020`, `CICIoMT2024` (**absent in ECU-IoHT**) |
| `MitM_Spoofing` | Layer-2/identity impersonation (`ARP Spoofing`, `Spoofing`) | `WUSTL-EHMS-2020`, `ECU-IoHT`, `CICIoMT2024` |
| `Recon` | Network discovery & scanning (`Nmap Port Scan`, `Recon-*`) | `ECU-IoHT`, `CICIoMT2024` (**absent in WUSTL**) |

---

## 2. Dataset-by-Dataset Inventory & Mapping

### A. WUSTL-EHMS-2020
- **Source File:** `dataset/raw/WUSTL_EHMS_2020/wustl-ehms-2020_with_attacks_categories.csv` (`16,318` rows)
- **Feature Schema:** `31` features (`23` network flow metrics + `8` patient biometrics). Dropped leakage (`SrcAddr`, `DstAddr`, `SrcMac`, `DstMac`, `Packet_num`) and 7 zero-variance columns (`Dir`, `Dport`, `SrcGap`, `DstGap`, `DIntPktAct`, `dMinPktSz`, `Trans`).
- **Group Column:** `Block_ID` (contiguous capture-burst index).
- **Important Generalization Note:** Row-level stratified split achieves ~88.8% Attack F1 (0.988 ROC-AUC), whereas `Block_ID` session-group holdout drops to **~19.5% Attack F1 (0.581 ROC-AUC)** because contiguous bursts share flow/patient baselines; both splits are reported honestly.

| Raw Label (`Attack Category`) | Binary (`Label`) | Multi-Class ID | Attack Family | Row Count |
| --- | --- | --- | --- | --- |
| `normal` | `0` (`Normal`) | `0` (`Normal`) | `Normal` | `14,272` |
| `Spoofing` | `1` (`Attack`) | `1` (`Spoofing`) | `MitM_Spoofing` | `1,124` |
| `Data Alteration` | `1` (`Attack`) | `2` (`Data Alteration`) | `Data_Alteration_Injection` | `922` |

*Absent families in WUSTL-EHMS-2020:* `DDoS_DoS`, `Recon`.

---

### B. ECU-IoHT
- **Source File:** `dataset/raw/ECU_IoHT/ECU_IoHT.xlsx` (`111,207` rows)
- **Feature Schema:** `14` packet-header and stateless protocol-flag features (`Protocol`, `Length`, `has_tcp_{syn,ack,fin,rst,psh,urg}`, `has_icmp_{req,rep}`, `has_arp_{who_has,is_at}`, `has_retransmit`, `has_dup_ack`). Strictly drops `No.`, `Time`, `Source`, `Destination`, and raw `Info` text/length.
- **Group Column:** `time_window_30s` (`int(Time // 30)` chronological 30-second capture windows, `198` unique windows). Used with `GroupShuffleSplit(test_size=0.20, random_state=42)` to prevent packet-adjacency leakage.
- **Dataset Observation (Honesty):** In this Wireshark capture, all `77,920` `ICMP` packets belong to `Smurf Attack` and all `2,359` `ARP` packets belong to `ARP Spoofing`, while `TCP` (`23,494` packets) contains `No Attack`, `Nmap Port Scan`, and `DoS Attack`.

| Raw Label (`Type of attack`) | Binary (`Type`) | Multi-Class ID | Attack Family | Row Count |
| --- | --- | --- | --- | --- |
| `No Attack` | `0` (`No Attack`) | `0` (`No Attack`) | `Normal` | `23,453` |
| `Smurf Attack` | `1` (`Attack`) | `1` (`Smurf Attack`) | `DDoS_DoS` | `77,920` |
| `DoS Attack` | `1` (`Attack`) | `2` (`DoS Attack`) | `DDoS_DoS` | `639` |
| `ARP Spoofing` | `1` (`Attack`) | `3` (`ARP Spoofing`) | `MitM_Spoofing` | `2,359` |
| `Nmap Port Scan` | `1` (`Attack`) | `4` (`Nmap Port Scan`) | `Recon` | `6,836` |

*Absent families in ECU-IoHT:* `Data_Alteration_Injection`.

---

### C. CICIoMT2024 (WiFi & MQTT Present; Bluetooth Absent on Disk)
- **Source Directory:** `dataset/raw/CICIoMT2024/wifi and mqtt/attacks/csv/{train,test}/*.csv` (`51` train CSVs = `7,160,831` rows; `21` test CSVs = `1,614,182` rows; total = `8,775,013` rows).
- **Bluetooth Status:** **`Bluetooth` subset (`dataset/raw/CICIoMT2024/bluetooth/`) is ABSENT on disk in this workspace and is therefore NOT claimed in evaluation metrics.** The loader `data/loaders/ciciomt2024.py` automatically detects and loads `dataset/raw/CICIoMT2024/bluetooth/` (or `Bluetooth/`) if CSVs are added later.
- **Feature Schema:** Native `45` numeric flow features (`Header_Length` through `Weight`). WUSTL-EHMS-2020 features are never forced onto CICIoMT2024.
- **Group Column:** `capture_group` (`<split>::<csv_stem>`) alongside the official capture-disjoint `train` vs. `test` PCAP CSV split.

| CSV Filename Prefix | Binary | Multi-Class ID | Attack Family | Train Rows | Test Rows |
| --- | --- | --- | --- | --- | --- |
| `Benign` | `0` (`Benign`) | `0` (`Benign`) | `Normal` | `192,732` | `37,607` |
| `TCP_IP-DDoS-{ICMP,SYN,TCP,UDP}*` | `1` (`Attack`) | `1` (`DDoS_DoS`) | `DDoS_DoS` | `4,779,859` | `1,066,764` |
| `TCP_IP-DoS-{ICMP,SYN,TCP,UDP}*` | `1` (`Attack`) | `1` (`DDoS_DoS`) | `DDoS_DoS` | `1,805,529` | `416,676` |
| `MQTT-DDoS-{Connect,Publish}_Flood` | `1` (`Attack`) | `1` (`DDoS_DoS`) | `DDoS_DoS` | `200,659` | `50,332` |
| `MQTT-DoS-{Connect,Publish}_Flood` | `1` (`Attack`) | `1` (`DDoS_DoS`) | `DDoS_DoS` | `57,149` | `11,636` |
| `Recon-{OS_Scan,Ping_Sweep,Port_Scan,VulScan}` | `1` (`Attack`) | `2` (`Recon`) | `Recon` | `103,726` | `27,676` |
| `ARP_Spoofing` | `1` (`Attack`) | `3` (`MitM_Spoofing`) | `MitM_Spoofing` | `16,047` | `1,744` |
| `MQTT-Malformed_Data` | `1` (`Attack`) | `4` (`Data_Alteration_Injection`) | `Data_Alteration_Injection` | `5,130` | `1,747` |
