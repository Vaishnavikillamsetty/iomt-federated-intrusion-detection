# Phase 5 Final Results Summary (Option C — Bounded Completion)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Phase 5 Final Empirical Results & Scientific Conclusions  
**Date:** December 2, 2026  
**Scope Executed:** Deterministic Tier 1 & Tier 2 Baselines (IID & Non-IID) + Preserved Stage 1a/1b Conditional-Noise Diagnostics (`Option C`)  

---

## 1. Epistemological Framing: Mandatory Distinctions

To maintain strict scientific accuracy across the dissertation and repository documentation, all Phase 5 outputs fall into **three strictly separated categories**:

1. **Deterministic Unperturbed Baselines (`Tier 1` and `Tier 2` — Authoritative Option C Completion):**
   - **Tier 1 (`tier1_untouched`):** Untouched Phase 4 LightGBM client boosters and sample-weighted soft-voting ensembles evaluated on `dataset/processed/test.csv` ($N = 3{,}264$, threshold `0.5`).
   - **Tier 2 (`tier2_clipped_zero_noise`):** Identical boosters processed through pure symmetric leaf clamping (`clip_leaf_values`, $C_{\text{leaf}} = 2.0$), `set_leaf_output()`, and full-tree persistence (`num_iteration=-1`) with **zero stochastic noise** ($\sigma^* = 0.0$, `nominal_epsilon = "inf"`, `seed = null`).
   - **Privacy Status:** Neither Tier 1 nor Tier 2 provides Differential Privacy or any privacy perturbation.
2. **Preliminary Fixed-Topology Conditional-Noise Experiments (`Stage 1a` & `Stage 1b` — Preserved Diagnostics):**
   - Evaluated **IID Client 0 only** at nominal $\epsilon = 50.0$, $\delta = 10^{-5}$, $C_{\text{leaf}} = 2.0$, across seed `42` (`Stage 1a`) and seeds `[42, 43, 44, 45, 46]` (`Stage 1b`) using partition-specific `SeedSequence([0, seed, 0])` + `default_rng`.
   - **Privacy Status:** Perturbation magnitude $\sigma^* = 40.849248$ was calibrated from the conditional fixed-topology vector bound $\Delta_2 = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}} = 272.7636$. Because LightGBM tree splits, split thresholds, and the central `StandardScaler` (`data_processing/preprocess.py`) are learned from private data without randomization, **Stage 1a/1b do NOT establish end-to-end Differential Privacy**.
3. **Formal Differential Privacy Guarantees (NOT Established — Future Research):**
   - **No formal record-level, model-level, or patient-level DP guarantee has been established in Phase 5.** Achieving end-to-end DP for gradient boosted decision trees requires a **formally private tree-learning mechanism** (e.g., DP-GBDT randomizing split selection via the Exponential Mechanism alongside privacy-preserving feature scaling), identified strictly as future architectural research.

---

## 2. Deterministic Baseline Findings (`Tier 1` & `Tier 2`, Authoritative `results/metrics/privacy_utility_tradeoff.json`)

### 2.1 Dynamic Booster Structure & Clipping Diagnostics (All Six Boosters)
All counts were extracted dynamically from each `.txt` booster via `dump_model()` traversal and persisted output reload checks:

| Partition | Client | `tree_count` | `leaves_per_tree` | `l_total` | Raw Leaf Range `[min, max]` | Raw Leaf Std | `clipped_leaf_count` ($C=2.0$) | `sensitivity_delta2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IID** | `0` | 150 | `[31] * 150` | 4,650 | `[-0.237273, +0.175170]` | `0.050264` | `0` | `272.7636` |
| **IID** | `1` | 150 | `[31] * 150` | 4,650 | `[-0.394132, +0.159614]` | `0.052002` | `0` | `272.7636` |
| **IID** | `2` | 150 | `[31] * 150` | 4,650 | `[-0.106881, +0.184793]` | `0.051117` | `0` | `272.7636` |
| **Non-IID** | `0` | 150 | `[31] * 150` | 4,650 | `[-0.100000, +0.161594]` | `0.050231` | `0` | `272.7636` |
| **Non-IID** | `1` | 150 | `[31] * 150` | 4,650 | `[-0.239340, +0.132967]` | `0.050959` | `0` | `272.7636` |
| **Non-IID** | `2` | 150 | `[31] * 150` | 4,650 | `[-0.281973, +0.100000]` | `0.052182` | `0` | `272.7636` |

- **Key Observation:** Every trained leaf weight across all six IID and Non-IID boosters lies naturally inside `[-0.394, +0.185]`, well within $[-2.0, +2.0]$. Thus `clipped_leaf_count = 0` for all six boosters at $C_{\text{leaf}} = 2.0$, and Tier 2 introduces zero clipping distortion (`Tier 2 == Tier 1` across all predictions).

### 2.2 Ensemble Reproduction & Deterministic Comparison (`N = 3,264`, Pre-Scaled `test.csv`, Verbatim `ensemble_meta.json` Weights)

| Ensemble | Acc | Attack Prec | Attack Recall | Attack F1 | Macro F1 | ROC-AUC | FPR | FNR | Latency (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IID Tier 1** (`Untouched`) | `95.68%` | `85.45%` | `78.97%` | **`82.08%`** | `89.81%` | `0.9746` | `1.93%` | `21.03%` | `0.006104` |
| **IID Tier 2** (`eps="inf"`) | `95.68%` | `85.45%` | `78.97%` | **`82.08%`** | `89.81%` | `0.9746` | `1.93%` | `21.03%` | `0.006299` |
| **Non-IID Tier 1** (`Untouched`) | `94.82%` | `92.86%` | `63.57%` | **`75.47%`** | `86.29%` | `0.9762` | `0.70%` | `36.43%` | `0.006700` |
| **Non-IID Tier 2** (`eps="inf"`) | `94.82%` | `92.86%` | `63.57%` | **`75.47%`** | `86.29%` | `0.9762` | `0.70%` | `36.43%` | `0.006180` |

- **Phase 4 Fidelity Check:** Both Tier 1 ensembles reproduced `results/metrics/federated_evaluation.json` with **`0.0` absolute difference** across all 8 non-timing evaluation metrics, using exact `ensemble_meta.json` weights verified within `<= 1e-12` (`sum = 1.0` within `<= 1e-6`).

---

## 3. Preliminary Conditional-Noise Diagnostics (`Stage 1a` & `Stage 1b`, IID Client 0, $\epsilon = 50.0$)

Preserved from `results/metrics/stage1a_smoke_results.json` and `results/metrics/stage1b_feasibility_results.json` (`n = 5`, `df = 4`, $t_{\text{crit}} = 2.776$, sample std `ddof=1`, `sigma_star = 40.849248`, `delta = 1e-5`, `delta2 = 272.7636`):

| Metric | Unperturbed IID Client 0 | Stage 1a (Seed `42`) | Stage 1b 5-Seed Mean | Sample Std (`ddof=1`) | 95% Student-$t$ CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.945466` | `0.385723` | **`0.502880`** | `0.104876` | `[0.372680, 0.633080]` |
| **Attack Precision** | `0.779661` | `0.070968` | **`0.079517`** | `0.032004` | `[0.039785, 0.119249]` |
| **Attack Recall** | `0.787286` | `0.322738` | **`0.310024`** | `0.228534` | `[0.026308, 0.593741]` |
| **Attack F1** | `0.783455` | `0.116351` | **`0.124591`** | `0.058926` | `[0.051436, 0.197745]` |
| **Macro F1** | `0.876130` | `0.322792` | **`0.383013`** | `0.039410` | `[0.334086, 0.431940]` |
| **ROC-AUC** | `0.962010` | `0.282337` | **`0.332813`** | `0.109723` | `[0.196595, 0.469031]` |
| **FPR** | `0.031874` | `0.605254` | **`0.469492`** | `0.146625` | `[0.287462, 0.651522]` |
| **FNR** | `0.212714` | `0.677262` | **`0.689976`** | `0.228534` | `[0.406259, 0.973692]` |
| **Latency (`ms/sample`)** | `0.004356` | `0.001896` | **`0.003224`** | `0.000756` | `[0.002285, 0.004162]` |

### 3.1 Technical Interpretation Notes
- **Accumulated Margin Noise Estimate:** Under the assumption of independent, equal-variance leaf noise contributions across the $T = 150$ visited trees per sample (as constructed by sampling independent $\mathcal{N}(0, (\sigma^*)^2)$ perturbations across tree leaves without direct per-sample margin measurement), the summed logit noise standard deviation is estimated at $\sqrt{150} \times 40.85 \approx 500.3$, which is orders of magnitude larger than the unperturbed leaf signal (`std = 0.0503`), saturating sigmoid probabilities to `0.0` and `1.0`.
- **Correct Interpretation of ROC-AUC < 0.5:** Four of the five seeds (`42, 44, 45, 46`) produced ROC-AUC values between `0.273` and `0.299` (5-seed mean `0.3328`). A ROC-AUC below `0.5` indicates an **inverse ranking association** — where random perturbation realizations happened to align tree leaf signs negatively with true attack labels — rather than automatically proving zero mutual information; nevertheless, because the sign and magnitude vary arbitrarily with random seeds (`seed 43` yielded `0.5283`), reliable positive intrusion detection is lost.
- **Preliminary Sample Size:** With $M = 5$ seeds, results are preliminary feasibility diagnostics only (e.g., two-sided 5-pair Wilcoxon signed-rank tests have minimum achievable $p_{\min} = 2 \cdot (1/2)^5 = 0.0625 > 0.05$).

---

## 4. Why Further Noise Sweeps Were Discontinued & Future Research Direction

1. **Empirical Discontinuation Rationale:** Because Stage 1b already demonstrated severe detection collapse at the mildest planned regime ($\epsilon = 50.0$: mean Attack F1 `12.46%` vs. `78.35%`, mean Accuracy `50.29%` vs. `94.55%`), executing additional Stage 2 Tier 3 sweeps at smaller nominal budgets ($\epsilon \in \{10.0, 5.0, 1.0\}$, requiring $\sigma^* \in [136.35, 1017.57]$) would merely reproduce severe noise saturation across 120+ redundant model files without revealing a usable operating point.
2. **Theoretical Limitation:** Even without utility collapse, the conditional fixed-topology sensitivity bound $\Delta_2 = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ **does not establish end-to-end Differential Privacy** for data-dependent LightGBM trees, because internal split features, split thresholds, and central `StandardScaler` statistics remain unprivatized.
3. **Future Research Direction:** Achieving formal, utility-preserving Differential Privacy for federated tree ensembles requires replacing post-hoc leaf perturbation with a **formally differentially private tree-learning mechanism** — such as DP-GBDT architectures using randomized split selection (e.g., Exponential Mechanism on gradient histograms), reduced ensemble leaf counts ($L_{\text{total}} \ll 4{,}650$), per-tree/per-round privacy composition accounting, and local or DP-sanitized feature normalization.
