# Phase 5 Implementation Plan (v14): Post-Stage 1b Empirical Reassessment & Stage 2 Decision Gate

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal & Scientific Reassessment (v14)  
**Date:** December 2, 2026  
**Status:** Incorporates Empirical Stage 1a & Stage 1b Findings ($\epsilon = 50.0$ Utility Collapse), Reassesses Stage 2 Scientific Value, Audits Assumptions & Gaps — Awaiting User Decision Before Any Stage 2 Action  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v12 | Strengthened `ensemble_records` referential integrity; all-tier dynamic topology verification; Stage 1b 9-metric reporting; deterministic single-run Tier 1/Tier 2 policy. |
| v13 | Added strict `ensemble_meta.json` weight validation (`<= 1e-12`); full saved-output topology verification; Stage 1a/1b/2 artifact isolation & non-silent-overwrite guard. |
| **v14** | **Post-Stage 1b reassessment: incorporated measured Stage 1a & Stage 1b empirical collapse at nominal $\epsilon = 50.0$; added quantitative noise-accumulation diagnosis; reassessed Stage 2 scientific meaningfulness and presented explicit Stage 2 decision options; explicitly contrasted empirical perturbation experiments vs. formally DP mechanisms; audited remaining mathematical assumptions, implementation gaps, and unsupported privacy claims.** |

---

## 1. Empirical Findings from Completed Stage 1a & Stage 1b

Both Stage 1a (`results/metrics/stage1a_smoke_results.json`) and Stage 1b (`results/metrics/stage1b_feasibility_results.json`) were executed strictly on **IID Client 0** (`models/federated/iid/client_0_booster.txt`) evaluated on `dataset/processed/test.csv` ($N = 3{,}264$, 31 pre-scaled features, threshold `0.5`). All Stage 1a/1b files and Phase 3/4 artifacts remain untouched.

### 1.1 Empirical Booster & Noise-Calibration Measurements
- **Dynamic Topology:** `tree_count = 150`, `leaves_per_tree = [31] * 150`, `l_total = 4,650`.
- **Raw Leaf Distribution:** min `-0.237273`, max `+0.175170`, mean `-0.008697`, std **`0.050264`**.
- **Clamping Impact ($C_{\text{leaf}} = 2.0$):** `clipped_leaf_count = 0` (all raw leaves fall well within $[-2.0, +2.0]$).
- **Dynamic Sensitivity ($\Delta_2$):** `272.763634`.
- **Analytical Gaussian Scale ($\epsilon = 50.0, \delta = 10^{-5}$):** `sigma_star = 40.849248` (CDF residual `1.914e-19 <= 1e-6`), which is **`812.7x` larger than the empirical leaf standard deviation**.
- **API & Fidelity Verification:** Zero clone prediction difference (`0.0`), zero in-memory `set_leaf_output`/`get_leaf_output` difference (`0.0`), zero save/reload leaf and prediction difference (`0.0`), exact Stage 1a-vs-1b seed-42 metric match (`0.0`), and exact repeat-seed determinism across all 5 seeds (`[42, 43, 44, 45, 46]`).

### 1.2 Measured Severe Utility Degradation at $\epsilon = 50.0$ (5 Seeds)

| Metric | Unperturbed Source (`client_0`) | Stage 1a (Seed `42`) | Stage 1b 5-Seed Mean | Stage 1b Sample Std (`ddof=1`) | Stage 1b 95% Student-$t$ CI ($df=4, t=2.776$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.945466` (94.55%) | `0.385723` | **`0.502880`** (50.29%) | `0.104876` | `[0.372680, 0.633080]` |
| **Attack Precision** | `0.779661` (77.97%) | `0.070968` | **`0.079517`** (7.95%) | `0.032004` | `[0.039785, 0.119249]` |
| **Attack Recall** | `0.787286` (78.73%) | `0.322738` | **`0.310024`** (31.00%) | `0.228534` | `[0.026308, 0.593741]` |
| **Attack F1** | `0.783455` (78.35%) | `0.116351` | **`0.124591`** (12.46%) | `0.058926` | `[0.051436, 0.197745]` |
| **Macro F1** | `0.876130` (87.61%) | `0.322792` | **`0.383013`** (38.30%) | `0.039410` | `[0.334086, 0.431940]` |
| **ROC-AUC** | `0.962010` | `0.282337` | **`0.332813`** | `0.109723` | `[0.196595, 0.469031]` |
| **FPR** | `0.031874` (3.19%) | `0.605254` | **`0.469492`** (46.95%) | `0.146625` | `[0.287462, 0.651522]` |
| **FNR** | `0.212714` (21.27%) | `0.677262` | **`0.689976`** (69.00%) | `0.228534` | `[0.406259, 0.973692]` |
| **Latency (`ms/sample`)** | `0.004356` | `0.001896` | **`0.003224`** | `0.000756` | `[0.002285, 0.004162]` |

### 1.3 Root-Cause Diagnosis of Utility Collapse
1. **Ensemble Log-Odds Saturation:** Each test sample visits one leaf in each of $T = 150$ trees. Adding independent noise $\mathcal{N}(0, (\sigma^*)^2)$ with $\sigma^* = 40.85$ per leaf adds random noise with standard deviation $\sqrt{150} \times 40.85 \approx \mathbf{500.3}$ to the summed logit margin $F(x)$ — whereas the unperturbed signal margin is on the order of $\mathcal{O}(1)$ (`leaf std = 0.050`).
2. **Degenerate Probability Polarization:** Logits of magnitude $\sim 10^2$ saturate the sigmoid function $\sigma(F(x))$ directly to `0.0` or `1.0` (`perturbed_prob_min = 0.0`, `perturbed_prob_max = 1.0`, seed-dependent `perturbed_prob_mean` swinging from `0.290` in seed 44 to `0.650` in seed 43).
3. **Worst-Than-Random Ranking:** Against the held-out attack prevalence of $409 / 3{,}264 = 12.53\%$, mean Attack Precision drops to `7.95%` and mean ROC-AUC drops to **`0.3328`** (with the entire 95% CI `[0.1966, 0.4690]` below random chance `0.50`). Detection capability is completely destroyed even at the loosest planned privacy parameter ($\epsilon = 50.0$).

---

## 2. Reassessment of Stage 2 Scientific Meaningfulness

> [!IMPORTANT]
> **Central Conclusion of Reassessment:**
> Executing the originally proposed Stage 2 sweep ($\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ across all 6 boosters and 5 seeds) **cannot produce a useful or discriminative privacy-utility tradeoff curve**, because detection utility is already completely destroyed at $\epsilon = 50.0$ ($\sigma^* = 40.85$). At $\epsilon \in \{10.0, 5.0, 1.0\}$, $\sigma^*$ escalates to **`136.35`**, **`243.27`**, and **`1,017.57`** ($2{,}713\times$ to $20{,}245\times$ leaf std), where logit noise variance grows by $11\times$ to $621\times$ further into total random saturation.

### 2.1 Explicit Stage 2 Decision Options (Awaiting User Selection)

Because the scientific goal has shifted from "finding a high-utility DP operating point" (proven infeasible under this mechanism) to "honestly documenting what fails and why," three mutually distinct Stage 2 options are presented for explicit user authorization:

| Option | Scope | Scientific Value | Limitations / Cost |
| :--- | :--- | :--- | :--- |
| **Option A (Recommended): Bounded Confirmation & Baseline Completion** | Run **Tier 1** (untouched IID + Non-IID ensembles verified against `federated_evaluation.json`), **Tier 2** (deterministic clipped zero-noise IID + Non-IID clients & ensembles — checking Non-IID `clipped_leaf_count` dynamically), and a **compact Stage 2 negative-result confirmation** (or single representative lower $\epsilon$ such as $\epsilon \in \{10.0, 50.0\}$ across IID & Non-IID ensembles, seeds `[42..46]`) strictly framed as empirical confirmation that worst-case post-hoc leaf-vector perturbation saturates ensembles. | Completes the three-tier empirical table cleanly for both IID and Non-IID partitions; proves empirically across ensembles (not just single Client 0) that naive fixed-topology worst-case perturbation collapses detection utility. | Still generates noise-saturated Tier 3 ensemble scores near random baseline; cannot claim DP or compare "meaningful utility differences" between collapsed $\epsilon$ levels. |
| **Option B: Original Full Stage 2 Sweep ($\epsilon \in \{1, 5, 10, 50\}$, 5 seeds, 6 clients)** | Execute the full v13 Stage 2 matrix (`120` perturbed `.txt` boosters + `40` noisy ensembles + Tier 1 + Tier 2). | Produces exhaustive numerical confirmation across all originally specified grid points with zero missing cells. | Low marginal scientific return at $\epsilon = 1, 5, 10$ since $\epsilon = 50$ already collapsed (`AUC = 0.33`); disk overhead (`~61 MB` across 120+ `.txt` files) solely to confirm continued random collapse. |
| **Option C: Conclude Empirical Perturbation at Stage 1b + Tier 1/Tier 2 Baselines Only** | Run Tier 1 and Tier 2 deterministic IID & Non-IID ensemble evaluations (zero noisy Stage 2 sweep beyond Stage 1b), and report Stage 1b (`epsilon=50.0`) as the decisive feasibility negative result motivating future true DP-GBDT architecture. | Zero wasted compute on already-collapsed $\epsilon \le 10$ grid points; crisp, honest scientific justification for early stopping at the feasibility gate. | Leaves Non-IID Tier 3 ensembles unmeasured empirically (only predicted from IID Stage 1b + P2 dynamic $\sigma^*$ calculations). |

> [!NOTE]
> **Explicit Rejection of Parameter Manipulation:** Under **none** of these options do we lower $C_{\text{leaf}}$ arbitrarily just to manufacture higher F1 numbers, nor shrink sensitivity via unjustified per-tree approximations. Even tightening $C_{\text{leaf}}$ to `0.25` (barely covering Client 0's empirical range `[-0.237, +0.175]`) still gives $\Delta_2 = 2 \times 0.25 \times \sqrt{4{,}650} = 34.09$ and $\sigma^*(\epsilon = 50.0) \approx 5.28$ ($105\times$ leaf std), **and still provides zero end-to-end DP because splits are data-dependent**.

---

## 3. Empirical Noise Experiments vs. Formally Privacy-Guaranteed Mechanisms

To prevent any conflation in the dissertation or Phase 5 artifacts, the distinction below is mandatory:

| Dimension | Phase 5 Empirical Conditional-Noise Experiment (Current System) | Formally Differentially Private Mechanism (e.g., DP-GBDT / DP-SGD) |
| :--- | :--- | :--- |
| **What is randomized?** | Only continuous terminal leaf weights **after** greedy unprivatized tree construction. | **Every data-dependent computation:** split feature selection (Exponential Mechanism), threshold binning, leaf values, and normalization statistics. |
| **Sensitivity foundation** | Idealized counterfactual assumption that tree topology $\mathcal{T}$ and $L_{\text{total}}$ are fixed and public constants. | Rigorous worst-case $L_1/L_2$ sensitivity proved over **all** neighboring datasets $D \sim D'$ without conditioning on private structure. |
| **Role of $\epsilon$** | **Nominal noise-calibration parameter** controlling $\sigma^*$ magnitude in an empirical stress test. | Formal worst-case privacy-loss bound ($e^\epsilon$) governing adversary distinguishability of any single record (or group). |
| **Preprocessing coupling** | `StandardScaler` fitted centrally on all 13,054 training rows in Phase 2 (`preprocess.py`), coupling clients. | Local-only scaling, data-independent domain bounds, or DP-sanitized global mean/variance mechanisms. |
| **Composition across clients** | **Parallel composition is invalid** and formally withdrawn. | Valid parallel composition strictly on uncoupled disjoint partitions, or sequential/RDP accounting across rounds. |
| **End-to-end DP guarantee** | **NONE** (no record-level, model-level, or patient-level DP guarantee). | Formal $(\epsilon, \delta)$-DP guarantee verifiable from mechanism proof and composition theorems. |

---

## 4. Audit of Mathematical Assumptions, Implementation Gaps & Unsupported Claims

### 4.1 Mathematical Assumptions (Why End-to-End DP Does Not Hold)
1. **Counterfactual Fixed Topology ($\mathcal{T}$ & $L_{\text{total}}$):** Phase 4 LightGBM boosters learned greedy histogram splits and thresholds directly from private WUSTL training data. Leaving internal nodes unperturbed leaks feature splits and thresholds directly in the `.txt` artifact, and changing one record can alter tree structures unpredictably.
2. **Central `StandardScaler` Coupling:** `data_processing/preprocess.py` fits `StandardScaler` across the entire 13,054-row training set before client splitting, coupling every client's input space and invalidating McSherry parallel composition.
3. **Record-Level vs. Temporal/Patient Burst Correlation:** WUSTL-EHMS-2020 exhibits temporal attack bursts (84 bursts identified in Phase 3/4 audits). A single patient or attack session generates many correlated flows; even a valid record-level $\epsilon$ would not protect longitudinal patient or burst trajectories.

### 4.2 Current Implementation Gaps (Verified Against Actual Codebase)
Inspecting `privacy/` and `tests/test_privacy.py` shows exact readiness vs. unimplemented Stage 2 components:
1. **`privacy/privacy_evaluator.py` Scope Gap:** Currently implements `--stage 1a` and `--stage 1b` only (`argparse` choices `["1a", "1b"]`). It does **not** yet implement:
   - Tier 1 and Tier 2 deterministic single-run orchestration (`run_tier1_and_tier2_baselines`).
   - Three-client sample-weighted soft-voting ensemble evaluation (`P_global = sum(w_k * P_k)` using persisted `ensemble_meta.json` weights) and creation of `ensemble_records`.
   - Paired CRN statistical comparison (paired $t$-test / descriptive Wilcoxon check) across $\epsilon$ levels.
   - Final Stage 2 export to `results/metrics/privacy_utility_tradeoff.json` and figure generation (`results/figures/privacy_utility_tradeoff.png`).
2. **Non-IID Empirical Inspection Gap:** While P1, P2, P7, and P9 run cleanly on all three Non-IID `.txt` boosters (`models/federated/non_iid/client_{0,1,2}_booster.txt`), their actual dynamic `tree_count`, `l_total`, `raw_min/max/std`, and Tier 2 `clipped_leaf_count` values have not yet been persisted to any Stage 1 JSON report (since Stage 1a/1b tested IID Client 0 only).
3. **`privacy/conditional_accountant.py` Ensemble Aggregation Helper:** Has `build_ensemble_record()` and `validate_ensemble_record()`, which are unit-tested on temporary artifacts in P7, but are not yet wired into a production Stage 2 pipeline.

### 4.3 Unsupported Privacy Claims Explicitly Prohibited
The project must **never** claim or imply:
- That any Tier 1, Tier 2, or Tier 3 model in Phase 5 is "differentially private" or satisfies $(\epsilon, \delta)$-DP.
- That $\epsilon = 50.0$ or $\epsilon \in \{1, 5, 10, 50\}$ provides a formal privacy guarantee or valid record-level sensitivity bound for LightGBM.
- That parallel composition yields a global federated privacy budget across IID or Non-IID clients.
- That Stage 1b 5-seed metrics (`M = 5`, Wilcoxon $p_{\min} = 0.0625 > 0.05$) establish statistically conclusive hypothesis-test results.
- That Stage 2 (if run) reveals a usable privacy-utility operating point (Stage 1b already shows collapse at $\epsilon = 50.0$).

---

## 5. Preserved Technical Standards & Artifact Rules

All lightGBM API rules (`dump_model()`, `model_to_string(num_iteration=-1)`, `set_leaf_output()`, `get_leaf_output()`, `save_model(..., num_iteration=-1)`), standardized numerical tolerances (`<= 1e-12` in-memory/CRN/weights; `<= 1e-6` reloaded leaves/predictions/residuals/weight-sum/baseline match), pre-scaled `test.csv` anti-double-scaling rules, relational `client_records` + `ensemble_records` schema, and Stage 1a/1b preservation rules from `phase5_implementation_plan_v13.md` remain fully in force.

- **Untouched Artifacts:** `models/baseline/*`, `models/federated/{iid,non_iid}/*`, `dataset/processed/*`, `results/metrics/federated_evaluation.json`, `results/metrics/stage1a_smoke_results.json`, `results/metrics/stage1b_feasibility_results.json`, `models/privacy/staging/*`, `models/privacy/iid/client_0_eps50.0_seed42..46.txt`.
- **Stop Condition:** No Stage 2 code will be written or executed until the user selects a Stage 2 option (Option A, Option B, or Option C) and provides explicit written approval.
