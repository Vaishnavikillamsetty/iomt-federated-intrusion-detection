# Phase 5 Implementation Plan (v8): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v8)  
**Date:** December 2, 2026  
**Status:** Full Serialization (`num_iteration=-1`), Tree-Count Assertions, `SeedSequence`/`default_rng` CRN, Phase 4 `ensemble_meta.json` Reproduction Gate, `.txt` Metadata Corrected — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v6 | Dynamic leaf count; exact procedures; $\epsilon=\infty$ defined; reproducibility metadata schema. |
| v7 | LightGBM API corrected to `dump_model()` + `set_leaf_output()`; individual vs. ensemble unit distinguished; `.txt` paths corrected. |
| **v8** | **Added `num_iteration=-1` to `model_to_string()` and `save_model()`; added tree-count invariance assertions across original/cloned/modified/reloaded boosters; replaced `numpy.random.seed()` with `SeedSequence`/`default_rng`; enforced loading exact persisted weights from `ensemble_meta.json` and Tier 1 Phase 4 reproduction verification; corrected `model_artifact` metadata spec to `.txt`; documented 5-seed Wilcoxon limitation.** |

---

## 1. Project Framing & Scope Disclaimers

> **Study Designation:** "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"

- **Nominal Epsilon:** $\epsilon$ is strictly a **nominal noise-calibration parameter under fixed-topology assumptions**. It is **not** a valid record-level sensitivity bound or DP guarantee for the actual released model.
- **No Formal Model-Level or Record-Level DP:** Tree structures, split features, thresholds, and central preprocessing normalization are derived from private data without sanitization.
- **Conditional Sensitivity Bound:** $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ applies solely to a fixed-dimension clipped leaf vector under counterfactual fixed public topology.
- **Record-Level Calibration Context Only:** No patient-level privacy claim is made or implied.
- **No Predetermined F1 Claims:** No speculative metric ranges are asserted.

---

## 2. Booster Validation: Actual `.txt` Artifacts & Dynamic Counts

All six Phase 4 client boosters exist as native LightGBM text artifacts (`.txt`), not `.joblib`. Tree counts and leaf counts **must be computed dynamically** for every artifact at runtime using `booster.dump_model()`.

| `model_artifact` Path | Partition | Client | Trees ($T$) | $L_{\text{total}} = \sum L_t$ | Leaf Std |
|:---|:---:|:---:|:---:|:---:|:---:|
| `models/federated/iid/client_0_booster.txt` | IID | 0 | 150 (observed) | **4,650** (observed) | 0.050 |
| `models/federated/iid/client_1_booster.txt` | IID | 1 | 150 (observed) | **4,650** (observed) | 0.052 |
| `models/federated/iid/client_2_booster.txt` | IID | 2 | 150 (observed) | **4,650** (observed) | 0.051 |
| `models/federated/non_iid/client_0_booster.txt` | Non-IID | 0 | TBV | TBV | TBV |
| `models/federated/non_iid/client_1_booster.txt` | Non-IID | 1 | TBV | TBV | TBV |
| `models/federated/non_iid/client_2_booster.txt` | Non-IID | 2 | TBV | TBV | TBV |

*TBV = To Be Validated dynamically during implementation.*

**Dynamic Computation Rule:** Never assume $L_{\text{total}} = 4{,}650$ or $L_{\text{total}} = T \times L$. Compute `leaves_per_tree = [count_leaves(t["tree_structure"]) for t in model_dict["tree_info"]]` and `L_total = sum(leaves_per_tree)` separately for every booster, then compute $\Delta_2$ and $\sigma^*$ from that booster's actual `L_total`.

---

## 3. Exact Leaf Extraction, Clipping, Perturbation & Booster Modification Procedure

> [!IMPORTANT]
> **Supported LightGBM API & Full-Tree Preservation:**
> - **Do NOT** construct modified boosters by editing JSON strings.
> - **ALWAYS pass `num_iteration=-1`** to `model_to_string(num_iteration=-1)` and `save_model(output_path, num_iteration=-1)` so all trained trees are preserved even if `best_iteration` is set (`> 0`) on a booster.
> - Assert `original.num_trees() == cloned.num_trees() == modified.num_trees() == reloaded.num_trees()` on every transformation.

### Step A: Booster Load & Leaf Extraction via `dump_model()`
1. Load booster from native text file: `original_booster = lgb.Booster(model_file=artifact_path)`.
2. Record tree count: `T_orig = original_booster.num_trees()`.
3. Extract full structure dictionary: `model_dict = original_booster.dump_model()`.
4. Assert `len(model_dict["tree_info"]) == T_orig`.
5. For each tree `tree_id` in `0 .. T_orig - 1`, recursively traverse `model_dict["tree_info"][tree_id]["tree_structure"]`:
   - **Internal nodes** contain `"split_index"`, `"split_feature"`, `"threshold"`, `"left_child"`, `"right_child"`.
   - **Leaf nodes** contain `"leaf_index"` and `"leaf_value"` (absence of `"split_feature"` / presence of `"leaf_index"`).
6. Record `(tree_id, leaf_index, leaf_value)` in canonical `(tree_id, leaf_index)` order.
7. Compute per-tree leaf counts `leaves_per_tree[tree_id]` and dynamic total: `L_total = sum(leaves_per_tree)`.

### Step B: Leaf Clamping
1. Clamp each extracted leaf value symmetrically to $[-C_{\text{leaf}}, +C_{\text{leaf}}]$ with $C_{\text{leaf}} = 2.0$:
   $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
2. Assert $\max_l |\tilde{v}_l| \le C_{\text{leaf}}$.
3. Record count of clipped leaves and min/max values before and after clamping.

### Step C: Dynamic Sensitivity Calculation
Compute separately for each actual booster using its dynamic `L_total`:
$$\Delta_2 = 2 \times C_{\text{leaf}} \times \sqrt{L_{\text{total}}}$$

### Step D: Analytical Gaussian Noise Calibration
For each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and $\delta = 10^{-5}$:
1. Compute $\sigma^*(\Delta_2, \epsilon, \delta)$ using `scipy.optimize.brentq` solving Balle & Wang (2018):
   $$\Phi\!\left(\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) - e^\epsilon\, \Phi\!\left(-\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) = \delta$$
2. Assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$.
3. **$\epsilon = \infty$ definition:** Set $\sigma^* = 0.0$ (Tier 2 clipped zero-noise deterministic reference; not a privacy regime).

### Step E: CRN Noise Generation via `SeedSequence` & `default_rng`

> [!NOTE]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.** It does not modify $(\epsilon, \delta)$ parameters or confer privacy protection.

1. Never use global `numpy.random.seed()`.
2. For experiment seed `s` (in `[42, 43, 44, 45, 46]`) and client ID `k` (in `{0, 1, 2}`), instantiate an isolated generator:
   ```text
   seed_seq = np.random.SeedSequence([s, k])
   rng = np.random.default_rng(seed_seq)
   Z_s_k = rng.standard_normal(L_total)
   ```
3. **Within client `k` and seed `s`:** Reuse the **exact same `Z_s_k`** across all $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$:
   $$\mathbf{\xi}_{\epsilon, s, k} = \sigma_k^*(\epsilon) \cdot \mathbf{Z}_{s, k}$$
4. **Across clients:** Different `(s, k)` tuples spawn distinct `SeedSequence([s, k])` child streams.
5. **Perturbed vector:** $\mathbf{v}_{\epsilon, s, k} = \tilde{\mathbf{v}}_k + \mathbf{\xi}_{\epsilon, s, k}$ (for $\epsilon = \infty$, $\mathbf{v}_{\infty, s, k} = \tilde{\mathbf{v}}_k$).

### Step F: Cloning, Leaf Modification & Structural Assertions
1. **Clone preserving all trees:**
   ```text
   original_model_str = original_booster.model_to_string(num_iteration=-1)
   modified_booster = lgb.Booster(model_str=original_model_str)
   assert modified_booster.num_trees() == original_booster.num_trees()
   ```
   *(Cloning uses `model_to_string(num_iteration=-1)` strictly to copy the booster without modifying source files; leaf modification never touches JSON/text.)*
2. **Apply perturbed values via `set_leaf_output()`:**
   ```text
   for (tree_id, leaf_index, new_val) in perturbed_leaves:
       modified_booster.set_leaf_output(tree_id, leaf_index, float(new_val))
   ```
3. **Verify leaves via `get_leaf_output()`:**
   Assert `abs(modified_booster.get_leaf_output(tree_id, leaf_index) - new_val) < 1e-9` for every leaf.
4. **Verify tree count and full non-leaf topology:**
   - Assert `modified_booster.num_trees() == original_booster.num_trees()`.
   - Recursively strip only `"leaf_value"` from every leaf dictionary in `original_booster.dump_model()` and `modified_booster.dump_model()`, and assert exact equality of the entire remaining `dump_model()` structure.

### Step G: Persistence & Reload Validation
1. Save modified booster preserving all trees to a new `.txt` file under `models/privacy/`:
   ```text
   modified_booster.save_model(output_path, num_iteration=-1)
   ```
2. Reload booster:
   ```text
   reloaded_booster = lgb.Booster(model_file=output_path)
   assert reloaded_booster.num_trees() == modified_booster.num_trees() == original_booster.num_trees()
   ```
3. Assert reloaded `get_leaf_output()` values match `modified_booster` within `1e-9` (or `1e-6` text precision — verify against float formatting tolerance).
4. Assert reloaded predictions match in-memory `modified_booster` predictions across all 3,264 test samples (`max_abs_diff < 1e-5`), with zero NaN/Inf values and all probabilities in `[0.0, 1.0]`.

---

## 4. Phase 4 Ensemble Fidelity & Benchmark Consistency

> [!IMPORTANT]
> **Strict Phase 4 Pre-Flight Gate:** Before evaluating Tier 2 or Tier 3 ensembles, the evaluator must verify exact reproduction of Phase 4 Tier 1 baselines without modifying any Phase 4 artifact.

### 4.1 Persisted Ensemble Metadata & Weights
Exact client weights and sample counts must be loaded directly from Phase 4 JSON files (never hardcoded or recomputed):
- **IID:** `models/federated/iid/ensemble_meta.json`
  - `client_weights`: `{"0": 0.3333844032480466, "1": 0.33330779837597674, "2": 0.33330779837597674}`
- **Non-IID:** `models/federated/non_iid/ensemble_meta.json`
  - `client_weights`: `{"0": 0.35521679178795773, "1": 0.363490117971503, "2": 0.2812930902405393}`

### 4.2 Mandatory Consistency Checks Prior to Tier 2 & Tier 3
1. **Weight Sum Check:** Assert `abs(sum(weights.values()) - 1.0) < 1e-6`.
2. **Feature Order & Preprocessing Check:** Load exact 31-feature list from `dataset/processed/feature_names.json` (`meta["features"]`) and select `df_test[feature_columns]` on `dataset/processed/test.csv`, ensuring identical column order and preprocessing (fitted via `models/baseline/preprocessor.joblib`) as Phase 4.
3. **Test Sample Count Check:** Assert `len(df_test) == 3264`.
4. **Threshold Check:** Use identical `0.5` binary decision threshold (`(probs >= 0.5).astype(int)`), matching `federated_learning/ensemble.py`.
5. **Untouched Tier 1 Baseline Verification:** Evaluate untouched Phase 4 `.txt` boosters with persisted weights from `ensemble_meta.json` and assert exact match (within `1e-6`) against `results/metrics/federated_evaluation.json`:
   - IID Tier 1: Accuracy `0.956801`, Precision `0.854497`, Recall `0.789731`, Attack F1 `0.820839`, ROC-AUC `0.974591`.
   - Non-IID Tier 1: Accuracy `0.948223`, Precision `0.928571`, Recall `0.635697`, Attack F1 `0.754717`, ROC-AUC `0.976246`.

### 4.3 Evaluation Unit Separation
- **Individual-Client Diagnostics (`"client_{k}_individual"`):** Used for Stage 1a/1b and per-client SNR diagnostics.
- **Three-Client Sample-Weighted Soft-Voting Ensemble (`"ensemble_iid"` / `"ensemble_non_iid"`):** Used to compare Tier 1 vs. Tier 2 vs. Tier 3 consistently. Individual-client and ensemble metrics are never mixed in the same comparison table.

---

## 5. Staged Feasibility Procedure

- **Stage 1a (One-Seed Smoke Test):** Client 0 (IID), seed `42`, $\epsilon = 50.0$, individual-client evaluation. Validates full API pipeline (`num_iteration=-1`, tree counts, `dump_model()`, `set_leaf_output()`, save/reload, inference validity) and records logit shift / F1 honestly.
- **Stage 1b (Five-Seed Feasibility Test):** Client 0 (IID), seeds `[42, 43, 44, 45, 46]`, $\epsilon = 50.0$, individual-client evaluation. Computes preliminary mean, std, and 95% Student's $t$ CI ($df=4, t=2.776$). **Stop & Report Gate** before Stage 2 approval.
- **Stage 2 (Full Multi-Seed Federated Sweep — Pending Review):** All 6 boosters across IID & Non-IID, 5 seeds via `SeedSequence([s, k])`, $\epsilon \in \{1.0, 5.0, 10.0, 50.0, \infty\}$, Tier 1/2/3 ensemble comparison + individual diagnostics. Explicitly notes that 5-pair two-sided Wilcoxon tests have $p_{\min} = 0.0625 > 0.05$ and cannot establish significance at $\alpha = 0.05$.

---

## 6. Reproducibility Metadata Schema

Every experimental record saved in `results/metrics/privacy_utility_tradeoff.json` must contain:

| Field | Type | Description |
|:---|:---:|:---|
| `client_id` | int\|str | `0`, `1`, `2` (or `"ensemble"` for soft-voting records) |
| `partition_type` | str | `"iid"` or `"non_iid"` |
| `model_artifact` | str | Actual `.txt` booster path, e.g. `"models/federated/iid/client_0_booster.txt"` (or list of 3 paths for ensemble) |
| `ensemble_weights_source` | str\|null | `"models/federated/{iid,non_iid}/ensemble_meta.json"` when evaluating ensembles |
| `tree_count` | int | Dynamically verified `booster.num_trees()` |
| `leaves_per_tree` | list[int] | Dynamic leaf count per tree from `dump_model()` |
| `l_total` | int | `sum(leaves_per_tree)` |
| `num_iteration_export` | int | Always `-1` (all trees preserved) |
| `clipping_threshold` | float | $C_{\text{leaf}} = 2.0$ |
| `sensitivity_delta2` | float | Dynamic $2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ |
| `nominal_epsilon` | float\|str | Nominal $\epsilon$ (`1.0`, `5.0`, `10.0`, `50.0`, or `"inf"`) |
| `sigma_star` | float | Dynamically calibrated $\sigma^*$; `0.0` for `"inf"` |
| `delta` | float | `1e-5` |
| `seed` | int | Experiment seed $s \in \{42, 43, 44, 45, 46\}$ |
| `seed_sequence_entropy` | list[int] | Explicit `[s, client_id]` passed to `SeedSequence` |
| `test_set_identifier` | str | `"dataset/processed/test.csv (N=3264)"` |
| `classification_threshold` | float | `0.5` |
| `evaluation_type` | str | `"stage1a_smoke"`, `"stage1b_feasibility"`, or `"stage2_full_sweep"` |
| `evaluation_unit` | str | `"client_{k}_individual"` or `"ensemble_{iid,non_iid}"` |
| `tier` | str | `"tier1_untouched"`, `"tier2_clipped_zero_noise"`, or `"tier3_noisy"` |
| `accuracy`, `attack_precision`, `attack_recall`, `attack_f1`, `macro_f1`, `roc_auc`, `fpr`, `fnr` | float | Evaluated test metrics |
| `crn_note` | str | `"CRN via SeedSequence([s, k]) + default_rng is experimental variance reduction within each client across epsilon values only. It is not a privacy mechanism."` |
| `scope_disclaimer` | str | `"Epsilon is a nominal noise-calibration parameter under fixed-topology assumptions. It is not a valid record-level sensitivity bound or DP guarantee for the released model."` |

---

## 7. Module Architecture & Preserved Artifacts

```text
privacy/
├── __init__.py
├── clipping.py                 # dump_model() traversal, dynamic sum(leaves_per_tree), clamping
├── differential_privacy.py     # Dynamic Analytical Gaussian solver, SeedSequence([s,k]) + default_rng CRN
├── conditional_accountant.py   # Dynamic sensitivity + schema-complete metadata + disclaimers
└── privacy_evaluator.py        # model_to_string(num_iteration=-1), set_leaf_output(), save_model(num_iteration=-1), Phase 4 fidelity check
```

**Strictly Preserved (Never Modified):**
- `models/baseline/lightgbm_baseline.joblib`, `models/baseline/preprocessor.joblib`
- `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`
- `models/federated/{iid,non_iid}/ensemble_meta.json`
- `dataset/processed/{train.csv,test.csv,feature_names.json}`
- `results/metrics/federated_evaluation.json`

**Phase 5 New Artifacts Only:**
- `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt`
- `results/metrics/privacy_utility_tradeoff.json`
- `results/figures/privacy_utility_tradeoff.png`

---

## 8. Stop Condition & Approval

**No implementation code will be written or executed until Mathematical Review (v7), Implementation Plan (v8), and Test Strategy (v7) have been reviewed and explicitly approved.**
