# Phase 5 Implementation Plan (v13): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v13)  
**Date:** December 2, 2026  
**Status:** Strengthened Phase 4 Weight Validation (`<= 1e-12`), Mandatory Output Artifact Topology Verification for All Tier 2/3 Clients, Explicit Stage 1a/1b/2 Artifact Lifecycle & Non-Overwrite Guard — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v11 | Parametric `model_artifact` and `output_artifact` paths; Tier 2/3 `clipped_leaf_count` cross-check; Tier 1/2/3 `ensemble_records` rules. |
| v12 | Strengthened `ensemble_records` referential integrity; all-tier dynamic topology verification; Stage 1b 9-metric reporting; deterministic single-run Tier 1/Tier 2 Stage 2 policy. |
| **v13** | **Added strict `ensemble_meta.json` Phase 4 weight validation (`<= 1e-12` exact match, finite/non-negative, sum `1.0` within `1e-6`, cross-tier identity, no recalculation); required full saved-output topology verification (`num_trees()`, exact `leaves_per_tree` list, `sum(leaves_per_tree)`) for every Tier 2/3 IID & Non-IID client; defined Stage 1a $\to$ Stage 1b $\to$ Stage 2 artifact isolation, non-silent-overwrite guard, and deterministic seed-42 comparison rules.** |

---

## 1. Project Framing & Scope Disclaimers

> **Study Designation:** "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"

- **Nominal Epsilon:** $\epsilon$ is strictly a **nominal noise-calibration parameter under fixed-topology assumptions**. It is **not** a valid record-level sensitivity bound or DP guarantee for the released model.
- **No Formal Record-Level, Model-Level, or Patient-Level DP:** Tree structures, split features, split thresholds, and central preprocessing parameters are derived from private data without sanitization.
- **Conditional Sensitivity Bound:** $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ applies solely to a fixed-dimension clipped leaf vector under counterfactual fixed public topology.
- **No Privacy Guarantee for Tier 1 or Tier 2:** Neither Tier 1 (untouched baseline) nor Tier 2 (clipped zero-noise reference) constitutes a privacy mechanism or privacy guarantee of any kind.
- **Parallel Composition Withdrawn:** Due to central `StandardScaler` coupling in `data_processing/preprocess.py`.
- **No Predetermined F1 Claims:** No speculative utility ranges are stated.

---

## 2. Booster Validation: Actual `.txt` Artifacts & Dynamic Counts

All six Phase 4 client boosters exist as native LightGBM text artifacts (`.txt`). Tree counts and leaf counts **must be computed dynamically** for every artifact at runtime using `booster.dump_model()`.

| `model_artifact` Path | Partition | Client | Trees ($T$) | $L_{\text{total}} = \sum L_t$ | Leaf Std |
|:---|:---:|:---:|:---:|:---:|:---:|
| `models/federated/iid/client_0_booster.txt` | IID | 0 | 150 (observed) | **4,650** (observed) | 0.050 |
| `models/federated/iid/client_1_booster.txt` | IID | 1 | 150 (observed) | **4,650** (observed) | 0.052 |
| `models/federated/iid/client_2_booster.txt` | IID | 2 | 150 (observed) | **4,650** (observed) | 0.051 |
| `models/federated/non_iid/client_0_booster.txt` | Non-IID | 0 | TBV | TBV | TBV |
| `models/federated/non_iid/client_1_booster.txt` | Non-IID | 1 | TBV | TBV | TBV |
| `models/federated/non_iid/client_2_booster.txt` | Non-IID | 2 | TBV | TBV | TBV |

**Dynamic Rule:** Compute `leaves_per_tree = [count_leaves(t["tree_structure"]) for t in model_dict["tree_info"]]` and `L_total = sum(leaves_per_tree)` separately for every booster across **Tier 1, Tier 2, and Tier 3**, then compute $\Delta_2$ and $\sigma^*$ dynamically where applicable. Never hardcode `4,650` leaves or `150` trees.

---

## 3. Exact Leaf Clipping, CRN Perturbation, Booster Modification & Persistence Procedure

> [!IMPORTANT]
> **Supported LightGBM API & Full-Tree Preservation:**
> - **Do NOT** construct modified boosters by editing JSON strings.
> - **ALWAYS pass `num_iteration=-1`** to `model_to_string(num_iteration=-1)` and `save_model(output_path, num_iteration=-1)` so all trees are preserved even when `best_iteration` is set.
> - Assert `original.num_trees() == cloned.num_trees() == modified.num_trees() == reloaded.num_trees()`.
> - **`set_leaf_output()` does NOT perform clipping:** All clamping is performed explicitly by the pure clipping function in `privacy/clipping.py` before calling `set_leaf_output()`.

### Step A: Booster Load & Leaf Extraction via `dump_model()`
1. Load `.txt` artifact: `original_booster = lgb.Booster(model_file=artifact_path)`.
2. Record tree count: `T_orig = original_booster.num_trees()`.
3. Extract dictionary: `model_dict = original_booster.dump_model()`.
4. Assert `len(model_dict["tree_info"]) == T_orig`.
5. Traverse `tree_structure` recursively for each tree `tree_id`: collect `(tree_id, leaf_index, leaf_value)` sorted canonically by `(tree_id, leaf_index)`.
6. Compute per-tree counts `leaves_per_tree` and dynamic total `L_total = sum(leaves_per_tree)`.

### Step B: Pure Leaf Clamping (`clip_leaf_values`)
1. Implement pure function `clip_leaf_values(values, c_leaf=2.0)`:
   $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
2. Assert $\max_l |\tilde{v}_l| \le C_{\text{leaf}}$. Record exact `clipped_leaf_count` (count of elements where $|\tilde{v}_l - v_l| > 0$) and min/max bounds.

### Step C: Per-Booster Dynamic Sensitivity Calculation (Tier 2 & Tier 3)
For Tier 2 and Tier 3, compute separately for each booster using its own dynamic `L_total`:
$$\Delta_2 = 2 \times C_{\text{leaf}} \times \sqrt{L_{\text{total}}}$$
*(Tier 1 does not apply leaf clipping; its `sensitivity_delta2` is recorded as `null`.)*

### Step D: Analytical Gaussian Noise Calibration
For Tier 3 ($\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$, $\delta = 10^{-5}$):
1. Solve for $\sigma^*(\Delta_2, \epsilon, \delta)$ via `scipy.optimize.brentq` on Balle & Wang (2018):
   $$\Phi\!\left(\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) - e^\epsilon\, \Phi\!\left(-\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) = \delta$$
2. Assert residual $|f(\sigma^*) - \delta| \le 10^{-6}$.
3. **Tier 2 ($\epsilon = \infty$) definition:** Set `nominal_epsilon = "inf"` and `sigma_star = 0.0`. Tier 2 is a deterministic clipped zero-noise experimental control and provides **no** privacy guarantee.

### Step E: Partition-Specific CRN via `SeedSequence` & `default_rng` (Tier 3 Only)

> [!NOTE]
> **CRN & Deterministic Execution Policy:**
> - **Tier 1 and Tier 2 perform NO random sampling.** Both `seed` and `seed_sequence_entropy` are recorded as `null` for Tier 1 and Tier 2, and neither tier is repeated across seeds.
> - **Tier 3 only:** IID (`partition_code = 0`) and Non-IID (`partition_code = 1`) use **separate partition-specific CRN streams** because their boosters have distinct data-dependent tree topologies and potentially distinct `L_total` dimensions. CRN pairing operates strictly across $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ within each `(partition_type, seed, client_id)`. CRN is an experimental variance-reduction technique only, not a privacy mechanism.

1. Never use global `numpy.random.seed()`.
2. Map partition type deterministically: `PARTITION_CODE = {"iid": 0, "non_iid": 1}`.
3. For Tier 3, instantiate generator:
   ```text
   entropy = [PARTITION_CODE[partition_type], int(seed), int(client_id)]
   rng = np.random.default_rng(np.random.SeedSequence(entropy))
   Z = rng.standard_normal(L_total)
   ```
4. Reuse the exact same `Z` for all finite $\epsilon$ evaluated under `(partition_type, seed, client_id)`:
   $$\mathbf{\xi}_{\epsilon} = \sigma^*(\epsilon) \cdot \mathbf{Z}, \qquad \mathbf{v}_{\epsilon} = \tilde{\mathbf{v}} + \mathbf{\xi}_{\epsilon}$$

### Step F: Cloning, Leaf Modification & Structural Assertions
1. Clone preserving all trees:
   ```text
   original_model_str = original_booster.model_to_string(num_iteration=-1)
   modified_booster = lgb.Booster(model_str=original_model_str)
   assert modified_booster.num_trees() == original_booster.num_trees()
   ```
2. Apply target leaf values (clamped $\tilde{v}_l$ for Tier 2, or perturbed $\mathbf{v}_\epsilon$ for Tier 3) via `set_leaf_output()`.
3. Verify in-memory leaf writes via `get_leaf_output()` against `<= 1e-12`.
4. Strip **only** `"leaf_value"` recursively from every leaf node in `original_booster.dump_model()` and `modified_booster.dump_model()`, and assert exact deep equality of the entire remaining `dump_model()` dictionary.

### Step G: Persistence, Reload & Output Topology Validation
For **every** Tier 2 and Tier 3 output artifact (across all IID and Non-IID clients):
1. Enforce the Stage 1/Stage 2 non-silent-overwrite lifecycle check (Section 7.2) before calling `save_model()`.
2. Save modified booster preserving all trees: `modified_booster.save_model(output_path, num_iteration=-1)`.
3. Reload both source and saved output artifacts:
   - `source_booster = lgb.Booster(model_file=source_artifact_path)`
   - `reloaded_booster = lgb.Booster(model_file=output_path)`
4. Dynamically extract tree counts and `leaves_per_tree` from **both** `source_booster.dump_model()` and `reloaded_booster.dump_model()`:
   - Assert `reloaded_booster.num_trees() == modified_booster.num_trees() == source_booster.num_trees()`.
   - Assert **exact equality** of complete `leaves_per_tree` lists: `reloaded_leaves_per_tree == source_leaves_per_tree`.
   - Assert equal total leaf counts: `sum(reloaded_leaves_per_tree) == sum(source_leaves_per_tree)`.
   - Confirm persistence neither removed nor added any trees or leaves.
5. Independently verify reloaded leaf outputs (`<= 1e-6`) and reloaded predictions (`<= 1e-6`) against Section 4.

---

## 4. Standardized Numerical Tolerances

All implementation checks and unit tests enforce these exact, unified tolerances:

| Verification Step | Exact Tolerance | Technical Justification & Verification Scope |
|:---|:---:|:---|
| **In-memory `set_leaf_output()` vs. `get_leaf_output()`** | `abs(actual - target) <= 1e-12` | Direct read/write of IEEE-754 `float64` leaf values inside LightGBM C++ memory without decimal text formatting. |
| **In-memory modified vs. saved/reloaded leaf outputs** | `abs(reloaded - in_mem) <= 1e-6` | Accounts for decimal floating-point formatting/parsing round-trip in LightGBM `.txt` model files. Checked independently on every extracted leaf node. |
| **In-memory modified vs. saved/reloaded predictions (and untouched clone vs. original predictions)** | `max(abs(p_a - p_b)) <= 1e-6` | **Independent empirical acceptance criterion** verified across all 3,264 held-out test samples. Because margin differences across $T$ trees can accumulate additively ($\Delta F(x) = \sum_{t=1}^T \delta_t(x)$), per-leaf text tolerance does not mathematically guarantee the same prediction tolerance; therefore, prediction equivalence is verified independently from the leaf check. |
| **Analytical Gaussian solver CDF residual** | `abs(f(sigma_star) - delta) <= 1e-6` | Root-finding accuracy target for `scipy.optimize.brentq`. |
| **CRN normalized perturbation reuse (`xi / sigma - Z`)** | `max(abs(xi / sigma - Z)) <= 1e-12` | Exact float64 scaling verification confirming reuse of identical `Z` array. |
| **Ensemble weights vs. `ensemble_meta.json` (Tier 1, 2, 3)** | `abs(w_rec - w_meta) <= 1e-12` | Verifies original Phase 4 float weights are loaded verbatim with zero recalculation or modification. |
| **Ensemble weight sum (`sum(w) - 1.0`) & Tier 1 baseline reproduction** | `<= 1e-6` | Exact verification of weight normalization and Tier 1 reproduction against `federated_evaluation.json`. |

---

## 5. Verified Phase 4 Preprocessing & Inference Pipeline (Anti-Double-Scaling)

Inspection of `data_processing/preprocess.py` (lines 66–123) and `federated_learning/ensemble.py` (lines 42–113) confirms the **exact** Phase 4 data flow:

1. **Preprocessing Stage (Already Executed in Phase 2):**
   - `data_processing/preprocess.py` encoded `Flgs` via `LabelEncoder`, fitted `StandardScaler` on `X_train` (13,054 rows), transformed `X_test`, and wrote **already-scaled feature values** directly to `dataset/processed/test.csv`.
   - `models/baseline/preprocessor.joblib` stores `scaler` and encoders strictly for *raw* unscaled telemetry inputs, **not** for `dataset/processed/test.csv`.
2. **Exact Phase 4 Inference Pipeline (`federated_learning/ensemble.py`):**
   - Load `df_test = pd.read_csv("dataset/processed/test.csv")` (3,264 rows) **without** calling `preprocessor.joblib`'s `scaler.transform()` (prevents accidental double scaling).
   - Load exact 31-feature order from `dataset/processed/feature_names.json` (`meta["features"]`) and slice `X_test = df_test[feature_columns].copy()`.
   - Load persisted weights verbatim from `models/federated/{iid,non_iid}/ensemble_meta.json`:
     - Verify finite and non-negative (`math.isfinite(w) and w >= 0.0`).
     - Verify `abs(sum(weights.values()) - 1.0) <= 1e-6`.
     - **Never recalculate or modify Phase 4 weights**; use the identical original Phase 4 weights across Tier 1, Tier 2, and Tier 3 (`<= 1e-12` cross-tier match).
   - Compute $P_k = \text{booster}_k.\text{predict}(X_{\text{test}})$, aggregate $P_{\text{global}} = \sum_{k=0}^{2} w_k P_k$, threshold at `0.5` (`(P_global >= 0.5).astype(int)`).
   - Verify untouched Tier 1 reproduces `results/metrics/federated_evaluation.json` within `<= 1e-6` before Tier 2 or Tier 3 evaluation.

---

## 6. Relational Metadata Schema & Tier-Specific Rules

### 6.1 Client-Record Field Rules Across Tiers (`client_records`)

Every record in `client_records` must satisfy all rules below (all 9 performance metrics — `accuracy`, `attack_precision`, `attack_recall`, `attack_f1`, `macro_f1`, `roc_auc`, `fpr`, `fnr`, and `latency_ms_per_sample` — must be recorded):

| Field | Tier 1: Untouched Original | Tier 2: Clipped Zero-Noise Control | Tier 3: Gaussian Perturbation |
|:---|:---:|:---:|:---:|
| `tier` | `"tier1_untouched"` | `"tier2_clipped_zero_noise"` | `"tier3_noisy"` |
| `model_artifact` | `models/federated/{partition_type}/client_{client_id}_booster.txt` | Same | Same |
| `output_artifact` | `null` (source read-only) | `models/privacy/{partition_type}/client_{client_id}_epsinf_deterministic.txt` | `models/privacy/{partition_type}/client_{client_id}_eps{nominal_epsilon}_seed{seed}.txt` |
| `tree_count`, `leaves_per_tree`, `l_total` | Verified dynamically from `model_artifact` | Verified dynamically from **both** `model_artifact` and reloaded `output_artifact` | Verified dynamically from **both** `model_artifact` and reloaded `output_artifact` |
| `num_iteration_export` | `null` | `-1` | `-1` |
| `clipping_threshold` | `null` | `2.0` | `2.0` |
| `clipped_leaf_count` | `0` | Exact count from applying `clip_leaf_values` to source leaves | Exact count from applying `clip_leaf_values` to source leaves |
| `sensitivity_delta2` | `null` (not calculated) | Dynamically calculated `2 * C * sqrt(L_total)` | Dynamically calculated `2 * C * sqrt(L_total)` |
| `nominal_epsilon` | `null` | `"inf"` | Finite float (`1.0`, `5.0`, `10.0`, `50.0`) |
| `sigma_star` | `0.0` | `0.0` | Dynamically computed float (`> 0.0`) |
| `delta` | `null` | `null` | `1e-5` |
| `seed` | `null` | `null` (deterministic; evaluated once) | Integer (`42`, `43`, `44`, `45`, `46`) |
| `seed_sequence_entropy` | `null` | `null` (deterministic; no RNG used) | `[partition_code, seed, client_id]` |
| `privacy_claim_status` | `"none_baseline_only"` | `"none_deterministic_control_only"` | `"none_nominal_calibration_only"` |

### 6.2 Ensemble-Record Field Rules & Referential Integrity (`ensemble_records`)

Every record in `ensemble_records` stores **only** ensemble-level metadata and all 9 metrics (`accuracy`, `attack_precision`, `attack_recall`, `attack_f1`, `macro_f1`, `roc_auc`, `fpr`, `fnr`, `latency_ms_per_sample`):

| Field | Tier 1 Ensemble | Tier 2 Ensemble | Tier 3 Ensemble |
|:---|:---:|:---:|:---:|
| `tier` | `"tier1_untouched"` | `"tier2_clipped_zero_noise"` | `"tier3_noisy"` |
| `nominal_epsilon` | `null` | `"inf"` | Finite float (`1.0`, `5.0`, `10.0`, `50.0`) |
| `delta` | `null` | `null` | `1e-5` |
| `seed` | `null` | `null` | Integer (`42`, `43`, `44`, `45`, `46`) |
| `privacy_claim_status` | `"none_baseline_only"` | `"none_deterministic_control_only"` | `"none_nominal_calibration_only"` |
| `ensemble_weights_source` | `models/federated/{partition_type}/ensemble_meta.json` | Same | Same |
| `client_weights` | Exact original weights from `ensemble_meta.json` (`<= 1e-12`) | Exact same weights (`<= 1e-12`) | Exact same weights (`<= 1e-12`) |
| `client_record_ids` | 3 distinct IDs linking to `client_records` | Same | Same |

**Strict Ensemble Referential-Integrity & Weight Invariants:**
1. `client_record_ids` contains **exactly three distinct** record IDs (`len(ids) == 3 and len(set(ids)) == 3`).
2. Every referenced ID exists in `client_records`.
3. The three referenced `client_records` have **exact `client_id` values `{0, 1, 2}`** (no duplicate client references allowed).
4. Every referenced client record matches the parent ensemble's `partition_type`, `tier`, `nominal_epsilon`, and `seed`.
5. The set of referenced client IDs matches `set(client_weights.keys()) == {"0", "1", "2"}`.
6. Every weight value in `client_weights` matches `models/federated/{partition_type}/ensemble_meta.json` within `<= 1e-12`, is finite and non-negative, sums to `1.0` within `<= 1e-6`, and is identical across Tier 1, Tier 2, and Tier 3 (`<= 1e-12`).
7. Ensemble records **never** contain singular client-specific fields (`tree_count`, `leaves_per_tree`, `l_total`, `sensitivity_delta2`, `sigma_star`, `seed_sequence_entropy`, `clipped_leaf_count`, `clipping_threshold`, `model_artifact`, `output_artifact`, `num_iteration_export`).

### 6.3 Illustrative Schema Example Across Tiers
*(Note: The `tree_count=150` and `l_total=4650` values below reflect observed IID Client 0 counts purely as an illustrative example; implementation and tests extract all topology counts dynamically from each booster artifact without hardcoding.)*

```json
{
  "client_records": [
    {
      "record_id": "stage2_full_sweep_iid_tier1_client0",
      "client_id": 0,
      "partition_type": "iid",
      "tier": "tier1_untouched",
      "model_artifact": "models/federated/iid/client_0_booster.txt",
      "output_artifact": null,
      "tree_count": 150,
      "leaves_per_tree": [31, "... (extracted dynamically)"],
      "l_total": 4650,
      "num_iteration_export": null,
      "clipping_threshold": null,
      "clipped_leaf_count": 0,
      "sensitivity_delta2": null,
      "nominal_epsilon": null,
      "sigma_star": 0.0,
      "delta": null,
      "seed": null,
      "seed_sequence_entropy": null,
      "privacy_claim_status": "none_baseline_only",
      "test_set_identifier": "dataset/processed/test.csv (N=3264)",
      "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
      "classification_threshold": 0.5,
      "evaluation_type": "stage2_full_sweep",
      "evaluation_unit": "client_0_individual",
      "metrics": {
        "accuracy": 0.945466,
        "attack_precision": 0.779661,
        "attack_recall": 0.787286,
        "attack_f1": 0.783455,
        "macro_f1": 0.876130,
        "roc_auc": 0.962010,
        "fpr": 0.031874,
        "fnr": 0.212714,
        "latency_ms_per_sample": 0.001843
      },
      "crn_note": "No stochastic perturbation applied.",
      "scope_disclaimer": "Tier 1 is the untouched Phase 4 baseline model. It provides no Differential Privacy guarantee."
    },
    {
      "record_id": "stage2_full_sweep_iid_tier2_inf_client0",
      "client_id": 0,
      "partition_type": "iid",
      "tier": "tier2_clipped_zero_noise",
      "model_artifact": "models/federated/iid/client_0_booster.txt",
      "output_artifact": "models/privacy/iid/client_0_epsinf_deterministic.txt",
      "tree_count": 150,
      "leaves_per_tree": [31, "... (extracted dynamically)"],
      "l_total": 4650,
      "num_iteration_export": -1,
      "clipping_threshold": 2.0,
      "clipped_leaf_count": 0,
      "sensitivity_delta2": 272.7636,
      "nominal_epsilon": "inf",
      "sigma_star": 0.0,
      "delta": null,
      "seed": null,
      "seed_sequence_entropy": null,
      "privacy_claim_status": "none_deterministic_control_only",
      "test_set_identifier": "dataset/processed/test.csv (N=3264)",
      "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
      "classification_threshold": 0.5,
      "evaluation_type": "stage2_full_sweep",
      "evaluation_unit": "client_0_individual",
      "metrics": {
        "accuracy": 0.0,
        "attack_precision": 0.0,
        "attack_recall": 0.0,
        "attack_f1": 0.0,
        "macro_f1": 0.0,
        "roc_auc": 0.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "latency_ms_per_sample": 0.0
      },
      "crn_note": "Tier 2 is deterministic zero-noise clamping; no RNG sampling executed.",
      "scope_disclaimer": "Tier 2 is a deterministic clipped control reference. It provides no Differential Privacy guarantee."
    },
    {
      "record_id": "stage2_full_sweep_iid_tier3_eps50.0_seed42_client0",
      "client_id": 0,
      "partition_type": "iid",
      "tier": "tier3_noisy",
      "model_artifact": "models/federated/iid/client_0_booster.txt",
      "output_artifact": "models/privacy/iid/client_0_eps50.0_seed42.txt",
      "tree_count": 150,
      "leaves_per_tree": [31, "... (extracted dynamically)"],
      "l_total": 4650,
      "num_iteration_export": -1,
      "clipping_threshold": 2.0,
      "clipped_leaf_count": 0,
      "sensitivity_delta2": 272.7636,
      "nominal_epsilon": 50.0,
      "sigma_star": 40.85,
      "delta": 1e-05,
      "seed": 42,
      "seed_sequence_entropy": [0, 42, 0],
      "privacy_claim_status": "none_nominal_calibration_only",
      "test_set_identifier": "dataset/processed/test.csv (N=3264)",
      "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
      "classification_threshold": 0.5,
      "evaluation_type": "stage2_full_sweep",
      "evaluation_unit": "client_0_individual",
      "metrics": {
        "accuracy": 0.0,
        "attack_precision": 0.0,
        "attack_recall": 0.0,
        "attack_f1": 0.0,
        "macro_f1": 0.0,
        "roc_auc": 0.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "latency_ms_per_sample": 0.0
      },
      "crn_note": "CRN via SeedSequence([0, 42, 0]) + default_rng is experimental variance reduction within each client across epsilon values only. It is not a privacy mechanism.",
      "scope_disclaimer": "Epsilon is a nominal noise-calibration parameter under fixed-topology assumptions. It is not a valid record-level sensitivity bound or DP guarantee for the released model."
    }
  ],
  "ensemble_records": [
    {
      "ensemble_record_id": "stage2_full_sweep_iid_tier1_ensemble",
      "partition_type": "iid",
      "tier": "tier1_untouched",
      "nominal_epsilon": null,
      "delta": null,
      "seed": null,
      "evaluation_type": "stage2_full_sweep",
      "evaluation_unit": "ensemble_iid",
      "ensemble_weights_source": "models/federated/iid/ensemble_meta.json",
      "client_weights": {
        "0": 0.3333844032480466,
        "1": 0.33330779837597674,
        "2": 0.33330779837597674
      },
      "client_record_ids": [
        "stage2_full_sweep_iid_tier1_client0",
        "stage2_full_sweep_iid_tier1_client1",
        "stage2_full_sweep_iid_tier1_client2"
      ],
      "privacy_claim_status": "none_baseline_only",
      "test_set_identifier": "dataset/processed/test.csv (N=3264)",
      "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
      "classification_threshold": 0.5,
      "metrics": {
        "accuracy": 0.956801,
        "attack_precision": 0.854497,
        "attack_recall": 0.789731,
        "attack_f1": 0.820839,
        "macro_f1": 0.898139,
        "roc_auc": 0.974591,
        "fpr": 0.019264,
        "fnr": 0.210269,
        "latency_ms_per_sample": 0.026113
      },
      "crn_note": "No stochastic perturbation applied.",
      "scope_disclaimer": "Tier 1 is the untouched Phase 4 baseline ensemble. It provides no Differential Privacy guarantee."
    },
    {
      "ensemble_record_id": "stage2_full_sweep_iid_tier3_eps50.0_seed42_ensemble",
      "partition_type": "iid",
      "tier": "tier3_noisy",
      "nominal_epsilon": 50.0,
      "delta": 1e-05,
      "seed": 42,
      "evaluation_type": "stage2_full_sweep",
      "evaluation_unit": "ensemble_iid",
      "ensemble_weights_source": "models/federated/iid/ensemble_meta.json",
      "client_weights": {
        "0": 0.3333844032480466,
        "1": 0.33330779837597674,
        "2": 0.33330779837597674
      },
      "client_record_ids": [
        "stage2_full_sweep_iid_tier3_eps50.0_seed42_client0",
        "stage2_full_sweep_iid_tier3_eps50.0_seed42_client1",
        "stage2_full_sweep_iid_tier3_eps50.0_seed42_client2"
      ],
      "privacy_claim_status": "none_nominal_calibration_only",
      "test_set_identifier": "dataset/processed/test.csv (N=3264)",
      "preprocessing_mode": "pre_scaled_test_csv_no_retransform",
      "classification_threshold": 0.5,
      "metrics": {
        "accuracy": 0.0,
        "attack_precision": 0.0,
        "attack_recall": 0.0,
        "attack_f1": 0.0,
        "macro_f1": 0.0,
        "roc_auc": 0.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "latency_ms_per_sample": 0.0
      },
      "crn_note": "CRN via partition-specific SeedSequence([0, s, k]) + default_rng is experimental variance reduction within each client across epsilon values only. It is not a privacy mechanism.",
      "scope_disclaimer": "Epsilon is a nominal noise-calibration parameter under fixed-topology assumptions. It is not a valid record-level sensitivity bound or DP guarantee for the released model."
    }
  ]
}
```

---

## 7. Staged Execution, Stage 1 Artifact Lifecycle & Integrity

### 7.1 Stage 1a $\to$ Stage 1b $\to$ Stop-and-Review $\to$ Stage 2 Approval Sequence
1. **Stage 1a (One-Seed Smoke Test):** Client 0 (IID), seed `42`, $\epsilon = 50.0$, individual-client evaluation (`"client_0_individual"`). Validates full LightGBM API pipeline (`num_iteration=-1`, dynamic extraction, `set_leaf_output`/`get_leaf_output`, full `dump_model()` non-leaf equality, save/reload tolerances) and metadata serialization.
2. **Stage 1b (Five-Seed Preliminary Feasibility Test):** Client 0 (IID), seeds `[42, 43, 44, 45, 46]`, $\epsilon = 50.0$, individual-client evaluation.
   - Explicitly reports **sample mean, sample standard deviation, and 95% Student's $t$ confidence interval** ($df = 4$, $t_{0.025, 4} = 2.776$) across all **nine metrics**: `accuracy`, `attack_precision`, `attack_recall`, `attack_f1`, `macro_f1`, `roc_auc`, `fpr`, `fnr`, and `latency_ms_per_sample`.
   - States explicitly that **five seeds provide preliminary feasibility diagnostics only, not statistically conclusive evidence** (including two-sided Wilcoxon $p_{\min} = 0.0625 > 0.05$).
   - **Stop-and-Review Gate:** Halts after Stage 1b to present empirical results for explicit review before Stage 2.
3. **Stage 2 (Full Federated Sweep — Only After Stage 1b Review & Approval):**
   - **Tier 1 (Untouched Baseline):** Deterministic; evaluated **once** per client (`client_records`) and **once** per partition ensemble (`ensemble_records`) for IID and Non-IID, with `seed = null` (no artificial seed repetitions).
   - **Tier 2 (Clipped Zero-Noise Control):** Deterministic; evaluated **once** per client (`client_records`) and **once** per partition ensemble (`ensemble_records`) for IID and Non-IID, with `seed = null` and `nominal_epsilon = "inf"` (no artificial seed repetitions).
   - **Tier 3 (Gaussian Perturbation):** Evaluated across all **five actual seeds** (`[42, 43, 44, 45, 46]`) via `SeedSequence([partition_code, seed, client_id])` and all finite $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ for both IID and Non-IID (individual clients + soft-voting ensembles), verifying Phase 4 Tier 1 pre-flight reproduction first.

### 7.2 Stage 1a, Stage 1b & Stage 2 Shared-Artifact Lifecycle (`iid`, `client 0`, `eps=50.0`, `seed=42`)

Because Stage 1a, Stage 1b, and Stage 2 all evaluate `(partition="iid", client=0, nominal_epsilon=50.0, seed=42)`, the implementation must enforce strict artifact isolation, distinct record naming, and a **non-silent-overwrite guard**:

1. **Distinct Metrics Files & Record IDs:**
   - **Stage 1a (`evaluation_type = "stage1a_smoke"`):** Writes metrics and records to `results/metrics/stage1a_smoke_results.json` with `record_id` prefix `"stage1a_smoke_"`.
   - **Stage 1b (`evaluation_type = "stage1b_feasibility"`):** Writes 5-seed metrics and CIs to `results/metrics/stage1b_feasibility_results.json` with `record_id` prefix `"stage1b_feasibility_"`. Never modifies `stage1a_smoke_results.json`.
   - **Stage 2 (`evaluation_type = "stage2_full_sweep"`):** Writes final full-sweep client and ensemble records to `results/metrics/privacy_utility_tradeoff.json` with `record_id` prefix `"stage2_full_sweep_"`.

2. **Preservation of Stage 1a Until Stage 1b Review & Non-Silent-Overwrite Guard:**
   - **Stage 1a execution:** Saves its `.txt` booster to `models/privacy/staging/stage1a_iid_client_0_eps50.0_seed42.txt` **and** writes `models/privacy/iid/client_0_eps50.0_seed42.txt` (if not already present). Both `results/metrics/stage1a_smoke_results.json` and the `staging/` snapshot remain untouched until Stage 1b review completes.
   - **Stage 1b execution on seed 42:** Never silently overwrites the existing `models/privacy/iid/client_0_eps50.0_seed42.txt`. When `models/privacy/iid/client_0_eps50.0_seed42.txt` already exists:
     1. Regenerate the candidate booster deterministically in memory using `SeedSequence([0, 42, 0])` + `default_rng`.
     2. Load both the existing `client_0_eps50.0_seed42.txt` and Stage 1a's preserved record (`stage1a_smoke_results.json`).
     3. Verify exact deterministic CRN equivalence before any replacement or reuse: equal `num_trees()`, equal `leaves_per_tree`, leaf differences `<= 1e-6` against the saved Stage 1a file (and `<= 1e-12` against in-memory CRN target), and prediction differences `<= 1e-6` across all 3,264 test samples.
     4. If any mismatch is detected, raise a `RuntimeError` and abort immediately without touching the existing artifact; if verified identical, either reuse the verified artifact directly or promote cleanly without deleting `results/metrics/stage1a_smoke_results.json` or the `staging/` snapshot until Stage 1b review completes.
   - **Stage 2 execution (after Stage 1b review & approval):** Preserves the exact final Stage 2 naming convention `models/privacy/{partition_type}/client_{k}_eps{e}_seed{s}.txt`. Applies the identical deterministic CRN consistency check whenever an existing Stage 1b artifact is encountered before writing or reusing it.

### 7.3 Preserved Artifacts & Stop Condition
- **Strictly Preserved:** `models/baseline/*`, `models/federated/{iid,non_iid}/client_{0,1,2}_booster.txt`, `models/federated/{iid,non_iid}/ensemble_meta.json`, `dataset/processed/*`, `results/metrics/federated_evaluation.json`.
- **Phase 5 New Artifacts Only:**
  - Staged smoke/feasibility outputs (isolated): `models/privacy/staging/`, `results/metrics/stage1a_smoke_results.json`, `results/metrics/stage1b_feasibility_results.json`.
  - Final Stage 2 booster artifacts: `models/privacy/{iid,non_iid}/client_{k}_eps{e}_seed{s}.txt` and `models/privacy/{iid,non_iid}/client_{k}_epsinf_deterministic.txt`.
  - Final evaluation & figure: `results/metrics/privacy_utility_tradeoff.json`, `results/figures/privacy_utility_tradeoff.png`.
- **Stop Condition:** No implementation code or tests will be written or executed until these planning documents are explicitly approved.
