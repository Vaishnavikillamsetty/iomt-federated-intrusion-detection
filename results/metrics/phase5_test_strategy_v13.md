# Phase 5 Test Strategy & Privacy Validation Protocol (v13)

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Privacy Validation & Test Protocol — Post-Stage 1b Reassessment (v13)  
**Date:** December 2, 2026  
**Status:** Updated with Actual Stage 1a/1b Collapse Findings, Reassessed Stage 2 Test Expectations (Negative-Result Verification Without Utility Thresholds), and Stage 2 Acceptance Tests (P11–P13) — Awaiting User Decision  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v11 | Strengthened P7 ensemble referential integrity; all-tier dynamic topology verification; Stage 1b 9-metric CI reporting; deterministic single-run Tier 1/Tier 2 policy. |
| v12 | Extended P7 to `ensemble_meta.json` weight validation (`<= 1e-12`) and reloaded output topology checks; updated P8 for Stage 1a/1b/2 lifecycle & non-overwrite guard. |
| **v13** | **Post-Stage 1b reassessment: documented actual 13/13 test pass status and Stage 1b empirical collapse (`AUC = 0.3328`, `Attack F1 = 12.46%` at $\epsilon = 50.0$); updated Stage 2 test expectations to expect noise-saturated degenerate outputs rather than an informative tradeoff curve; added explicit Stage 2 tests P11 (ensemble soft-voting aggregation), P12 (Stage 2 artifact & schema completeness under selected option), and P13 (CRN paired summary & negative-result reporting checks); clarified what tests do and do not prove regarding DP.** |

---

## 1. Epistemological Testing Principles (Post-Stage 1b Update)

> [!CAUTION]
> **What Software & Validation Tests CAN and CANNOT Prove:**
> 1. **CANNOT Prove Differential Privacy:** Tests `P1`–`P13` verify numerical fidelity, dynamic leaf counting, API serialization, schema compliance, and deterministic CRN engineering. Because Phase 4 tree splits, split thresholds, and `StandardScaler` statistics are data-dependent and unprivatized, **no passing test establishes record-level, model-level, or patient-level DP**.
> 2. **Expected Empirical Outcome Under Conservative Calibration:** Stage 1b empirically demonstrated severe detection collapse at the mildest planned regime ($\epsilon = 50.0$, $\sigma^* = 40.85 \approx 813\times$ leaf std `0.050`: mean Attack F1 `12.46%` vs. `78.35%` unperturbed, mean ROC-AUC `0.3328`). Therefore, Stage 2 Tier 3 tests **must expect degenerate/near-random utility** across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and must **not** assert utility superiority, minimum F1/AUC, or statistical separation between saturated noise regimes.
> 3. **Neither Tier 1 nor Tier 2 Provides Privacy:** Both are baseline/control evaluation references only.
> 4. **Zero-Tolerance Integrity:** Any test failing due to missing files, schema errors, silent overwrites, or Phase 4 baseline drift must abort rather than silently passing.

---

## 2. Current Verified Test Baseline (Stage 1a & Stage 1b Complete)

All 13 existing tests in `tests/test_privacy.py` passed (`13/13`) after Stage 1b execution:
- `P1`–`P6`, `P7` (isolated temp workspace across all 6 IID/Non-IID boosters & Tiers 1–3), `P8` (Stage 1a JSON + non-silent-overwrite guard), `P8b` (Stage 1b 5-seed records & exact `ddof=1` Student-$t$ 95% CIs), `P9` (dimension-safe CRN), and `P10` (pre-scaled `test.csv` Phase 4 Tier 1 baseline reproduction within `<= 1e-6`).

---

## 3. Standardized Numerical Tolerances (Unchanged)

| Check Type | Exact Standardized Tolerance | Rationale |
|:---|:---:|:---|
| In-memory `set_leaf_output()` / `get_leaf_output()` | `<= 1e-12` | Direct IEEE-754 `float64` memory read/write inside LightGBM C++ structures. |
| In-memory modified vs. disk-reloaded leaf outputs | `<= 1e-6` | Decimal text formatting/parsing round-trip check across all leaves. |
| In-memory modified vs. disk-reloaded predictions (and untouched clone vs. original) | `<= 1e-6` | Independent empirical acceptance criterion verified across all 3,264 test samples. |
| Analytical Gaussian solver CDF residual (`|f(sigma*) - delta|`) | `<= 1e-6` | Root-finding accuracy for `scipy.optimize.brentq`. |
| CRN normalized perturbation reuse (`xi / sigma* - Z`) | `<= 1e-12` | Exact float64 scaling verification confirming reuse of `Z`. |
| Ensemble weights vs. `ensemble_meta.json` (Tier 1, 2, 3) | `<= 1e-12` | Verifies persisted Phase 4 float weights are used verbatim without recalculation. |
| Ensemble weight sum (`sum(w) - 1.0`) & Tier 1 baseline metric match | `<= 1e-6` | Exact check of weight normalization and Tier 1 reproduction. |

---

## 4. Expected Outputs for Any Authorized Stage 2 Work

Depending on which Stage 2 decision option the user authorizes in `phase5_implementation_plan_v14.md` Section 2.1:

### 4.1 Expected Numerical & Structural Outputs
1. **Tier 1 (Untouched Baselines — Deterministic Single Run, `seed = null`):**
   - Expected exact match against `results/metrics/federated_evaluation.json` (`<= 1e-6`):
     - IID Ensemble: Accuracy `95.68%`, Attack F1 `82.08%`, ROC-AUC `0.9746`.
     - Non-IID Ensemble: Accuracy `94.82%`, Attack F1 `75.47%`, ROC-AUC `0.9762`.
2. **Tier 2 (Clipped Zero-Noise Controls — Deterministic Single Run, `seed = null`, `nominal_epsilon = "inf"`):**
   - **IID Client 0–2:** Because Client 0 raw leaves are bounded within `[-0.237, +0.175]` (`clipped_leaf_count = 0` at `c_leaf = 2.0`), if Clients 1 and 2 also have leaves inside `[-2.0, +2.0]`, Tier 2 IID ensemble predictions are expected to match Tier 1 closely or identically (to be empirically recorded without hardcoding).
   - **Non-IID Client 0–2:** Exact `tree_count`, `l_total`, `raw_min/max`, and `clipped_leaf_count` remain to be measured dynamically from `models/federated/non_iid/client_{0,1,2}_booster.txt`; any non-zero clipping distortion will appear strictly in Tier 1 vs. Tier 2 comparison.
3. **Tier 3 (Noisy Perturbation, if authorized under Option A or Option B):**
   - **Expected Utility Behaviour:** Based on Stage 1b (`Attack F1 = 12.46%`, `AUC = 0.3328` at $\epsilon = 50.0$), ensemble and per-client scores at $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ ($\sigma^* \ge 40.85$) are expected to exhibit **severe utility degradation / degenerate near-random predictions** (`ROC-AUC` near `0.5` or polarized below/around `0.5`, high FPR/FNR variance across seeds, polarized output probabilities near `0.0` or `1.0`).
   - **Output Artifacts Expected:**
     - Authoritative JSON: `results/metrics/privacy_utility_tradeoff.json` containing relational `client_records`, `ensemble_records`, statistical summaries (`mean`, `sample_std_ddof1`, 95% Student-$t$ CI with `t=2.776`), paired CRN descriptive differences, and mandatory non-DP disclaimers.
     - Comparative figure (if Stage 2 ensemble sweep runs): `results/figures/privacy_utility_tradeoff.png` clearly annotating noise-saturation collapse and showing Tier 1/Tier 2 deterministic baselines vs. Tier 3 noisy runs without misleading "DP guarantee" labels.

---

## 5. Proposed Stage 2 Acceptance Tests (`P11`–`P13`, To Be Implemented Only If Stage 2 Is Authorized)

All existing tests `P1`–`P10` (`13/13`) remain active. If Stage 2 execution is authorized, add these exact verification tests:

| ID | Proposed Test Function | Component | Exact Assertions & Expected-Output Validation Rules |
|:---:|:---|:---|:---|
| **P11** | `test_stage2_soft_voting_ensemble_pipeline` | `privacy/privacy_evaluator.py` | Verify three-client soft-voting aggregation $P_{\text{global}} = \sum_{k=0}^{2} w_k P_k$ on `X_test` (`3,264` rows, pre-scaled without `preprocessor.joblib`) using verbatim weights from `ensemble_meta.json`: (a) Tier 1 ensemble reproduces `federated_evaluation.json` within `<= 1e-6`; (b) weighted probabilities stay strictly finite and in `[0.0, 1.0]` even when individual noisy clients polarize to `0.0` / `1.0` under $\epsilon = 1.0$; (c) threshold `0.5` yields finite metrics across all 9 required keys. |
| **P12** | `test_stage2_relational_json_and_artifact_completeness` | `privacy/conditional_accountant.py` + `privacy/privacy_evaluator.py` | Validate persisted `results/metrics/privacy_utility_tradeoff.json` under the authorized Stage 2 scope (Option A, B, or C): (a) **every** `client_records` entry passes `validate_client_record()` (dynamic topology match against both source & saved `.txt`, actual `clipped_leaf_count`, strict Tier 1/2/3 null/zero rules); (b) **every** `ensemble_records` entry passes `validate_ensemble_record()` (exact `ensemble_meta.json` weights `<= 1e-12`, 3 distinct `client_record_ids` matching `partition_type`/`tier`/`nominal_epsilon`/`seed`, zero prohibited singular fields); (c) Tier 1 and Tier 2 emit **exactly one** deterministic record per client and per ensemble (`seed is None`, zero artificial seed repetitions); (d) Stage 1a and Stage 1b artifacts remain intact and preserved unless explicitly archived after approval; (e) non-overwrite safeguard verified on existing seed-42..46 IID Client 0 `.txt` artifacts from Stage 1b (reused cleanly after verification, never corrupted or silently altered). |
| **P13** | `test_stage2_crn_statistical_summary_and_disclaimers` | `privacy/privacy_evaluator.py` | Validate statistical reporting in `privacy_utility_tradeoff.json`: (a) all Tier 3 summaries compute `sample_std_ddof1` (`ddof=1`) and 95% Student-$t$ CI (`n=5, df=4, t_critical=2.776`) across all 9 metrics; (b) if paired CRN comparisons across $\epsilon$ levels are included, verify `p_min >= 0.0625` disclosure is present for any 5-pair Wilcoxon diagnostic and no false claim of $\alpha = 0.05$ Wilcoxon significance is made; (c) **zero assertions requiring F1/AUC superiority or non-collapse across $\epsilon$**; (d) `scientific_disclaimer` explicitly states no end-to-end DP guarantee is established. |

---

## 6. Explicitly Withdrawn Tests & Stop Rule

- **Withdrawn:** `test_parallel_composition_accounting` (invalidated by centralized `StandardScaler` coupling).
- **Artifact Integrity:** All Phase 3, Phase 4, Stage 1a, and Stage 1b models and JSON reports remain strictly read-only during this reassessment.
- **Stop Rule:** No Stage 2 implementation code, test additions (`P11`–`P13`), or experiments will be written or executed until the user selects a Stage 2 path (Option A, B, or C) and grants explicit approval.
