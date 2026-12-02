# Phase 5 Implementation Plan (v7): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v7)  
**Date:** November 30, 2026  
**Status:** LightGBM API Corrected (`dump_model` + `set_leaf_output`); Client/Ensemble Evaluation Distinguished; CRN Client Indexing Specified — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
|:---:|:---|
| v5 | Scaler coupling; CRN introduced; conditional accountant renamed. |
| v6 | Dynamic leaf count; exact procedures specified; epsilon-infinity defined. |
| **v7** | **API corrected: JSON serialization replaced by `dump_model()` + `set_leaf_output()`; independent client noise streams specified; individual-client vs. ensemble evaluation distinguished; Stage 1 smoke-test vs. Stage 2 five-seed feasibility clarified.** |

---

## 1. Project Framing & Scope Disclaimers

> **Study Designation:** "Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"

- **Nominal Epsilon:** A noise-calibration parameter conditioned on fixed public tree topology. **Not** an unconditional model-level DP guarantee.
- **No Formal Model-Level DP:** Tree structures, split features, and thresholds are learned from private data. This experiment **DOES NOT establish record-level or model-level DP** for the released model.
- **Conditional Sensitivity Bound:** $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ is valid **strictly conditioned on identical fixed tree topology and fixed $L_{\text{total}}$**.
- **Record-Level Only:** No patient-level privacy claim is made.
- **No Predetermined F1 Claims:** No speculative metric ranges are stated.

---

## 2. Booster Validation: Actual Tree & Leaf Counts

All six Phase 4 client boosters must be validated dynamically at implementation time via `booster.dump_model()`. The figures below are reference observations only; implementation must never hard-code them.

| Artifact Path | Partition | Client | Trees ($T$) | $L_{\text{total}}$ (observed) | Leaf Std |
|:---|:---:|:---:|:---:|:---:|:---:|
| `models/federated/iid/client_0_booster.txt` | IID | 0 | 150 | **4,650** | 0.050 |
| `models/federated/iid/client_1_booster.txt` | IID | 1 | 150 | **4,650** | 0.052 |
| `models/federated/iid/client_2_booster.txt` | IID | 2 | 150 | **4,650** | 0.051 |
| `models/federated/non_iid/client_0_booster.txt` | Non-IID | 0 | TBV | TBV | TBV |
| `models/federated/non_iid/client_1_booster.txt` | Non-IID | 1 | TBV | TBV | TBV |
| `models/federated/non_iid/client_2_booster.txt` | Non-IID | 2 | TBV | TBV | TBV |

**Validation rule:** If any booster has $L_{\text{total}}$ different from the reference, $\Delta_2$ must be recomputed from the actual value. Leaf counts for Non-IID boosters are marked TBV (To Be Validated) because different class distributions may produce different early-stopping behaviour.

---

## 3. Exact Leaf Extraction, Clipping, Perturbation & Reconstruction Procedure

> [!IMPORTANT]
> **Supported LightGBM API only.** JSON serialization (`model_to_string()` + `json.loads()` + `lgb.Booster(model_str=json.dumps(...))`) is **not used** for booster reconstruction. The correct approach uses `booster.dump_model()` for structure inspection, `set_leaf_output(tree_id, leaf_id, value)` for in-place value modification, and `booster.save_model()` / `lgb.Booster(model_file=...)` for artifact persistence and reload.

### Step A: Leaf Extraction via `dump_model()`
1. Load the booster from its native text format: `booster = lgb.Booster(model_file=artifact_path)` where `artifact_path` is the `.txt` model file (e.g. `models/federated/iid/client_0_booster.txt`).
2. Obtain the full model structure: `model_dict = booster.dump_model()`.
3. Access the tree list: `trees = model_dict["tree_info"]` — a list of $T$ tree dictionaries.
4. For each tree $t$ (index `tree_id = t`), recursively traverse the `"tree_structure"` sub-dictionary:
   - **Internal nodes** contain keys `"split_index"`, `"split_feature"`, `"threshold"`, `"left_child"`, `"right_child"`.
   - **Leaf nodes** contain keys `"leaf_index"` and `"leaf_value"` (and have no `"split_feature"` key).
5. For each leaf node found, record: `(tree_id, leaf_index, leaf_value)`.
6. Compute leaf count per tree: `leaves_per_tree[t] = count of leaf nodes in tree t`.
7. Compute total leaf count **dynamically**: `L_total = sum(leaves_per_tree)`.
8. Build the flat extraction: `v_raw = [leaf_value for each (tree_id, leaf_index, leaf_value) in traversal order]`.

### Step B: Leaf Clamping
1. Apply element-wise symmetric clamping:
   $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
   with $C_{\text{leaf}} = 2.0$.
2. Record: count of leaves clamped, maximum absolute value before and after.
3. Store the mapping `clipped_leaves = [(tree_id, leaf_index, clipped_value), ...]`.

### Step C: Dynamic Sensitivity Calculation
Compute from actual `L_total`:
$$\Delta_2 = 2 \times C_{\text{leaf}} \times \sqrt{L_{\text{total}}}$$
Record this value in reproducibility metadata before noise is generated.

### Step D: Gaussian Noise Calibration
For each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and $\delta = 10^{-5}$:
1. Solve for $\sigma^*(\Delta_2, \epsilon, \delta)$ via `scipy.optimize.brentq` on:
   $$\Phi\!\left(\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) - e^\epsilon\, \Phi\!\left(-\tfrac{\Delta_2}{2\sigma} - \tfrac{\epsilon\sigma}{\Delta_2}\right) = \delta$$
2. Assert solver residual $|f(\sigma^*) - \delta| \le 10^{-6}$.

**$\epsilon = \infty$ definition:** Set $\sigma^* = 0.0$. This is the Tier 2 clipped zero-noise reference. It is not a privacy regime.

### Step E: Common Random Numbers (CRN) Noise Generation

> [!NOTE]
> **CRN is an experimental variance-reduction technique for simulation pairing. It is not a privacy mechanism and does not alter $(\epsilon, \delta)$ parameters.**

**Within a single client, across $\epsilon$ values (CRN sharing):**
- For client $k$ and seed $s$: use a **client-indexed seed offset** `seed_k = s + k * 100` to initialise the RNG.
- Sample the base standard Gaussian vector once: `numpy.random.seed(seed_k); Z_s_k = numpy.random.standard_normal(L_total)`.
- For all $\epsilon$ values evaluated for client $k$ under seed $s$, the perturbation is:
  $$\mathbf{\xi}_{\epsilon, s, k} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s^{(k)}$$
- The **same** $\mathbf{Z}_s^{(k)}$ is used for all $\epsilon$ under seed $s$ and client $k$ (CRN pairing within client).

**Across clients (independent streams):**
- Because `seed_k = s + k * 100` differs per client, $\mathbf{Z}_s^{(k)}$ is statistically independent across clients.
- Independent client noise streams are required: even under IID partitioning, each client's perturbation direction must be uncorrelated with other clients' perturbations.

**Perturbed leaf vector:**
$$\mathbf{v}_{\epsilon, s, k} = \tilde{\mathbf{v}}_k + \sigma^*(\epsilon) \cdot \mathbf{Z}_s^{(k)}$$

For $\epsilon = \infty$: $\sigma^* = 0$, so $\mathbf{v}_{\infty, s, k} = \tilde{\mathbf{v}}_k$ regardless of seed.

### Step F: Booster Modification via `set_leaf_output()`
1. **Clone** the original booster using its native model string:
   ```
   original_model_str = original_booster.model_to_string()
   modified_booster = lgb.Booster(model_str=original_model_str)
   ```
   This produces a fully independent in-memory copy with the original topology intact. The clone is created from `model_to_string()` **only for cloning**, not for leaf value manipulation.
2. Apply all perturbed leaf values using the supported API:
   ```
   for (tree_id, leaf_index, perturbed_value) in perturbed_leaves:
       modified_booster.set_leaf_output(tree_id, leaf_index, perturbed_value)
   ```
3. **Verify** every written value using `get_leaf_output()`:
   ```
   for (tree_id, leaf_index, perturbed_value) in perturbed_leaves:
       assert abs(modified_booster.get_leaf_output(tree_id, leaf_index) - perturbed_value) < 1e-9
   ```
4. Assert that all internal structural fields in `modified_booster.dump_model()` (all `"split_feature"`, `"threshold"`, `"split_index"`, `"left_child"`, `"right_child"` fields) are **byte-for-byte identical** to those in the original booster.

### Step G: Artifact Persistence & Reload
1. Save modified booster to a **separate new artifact** (never overwriting the original):
   ```
   modified_booster.save_model(output_path)
   ```
2. Reload for inference validation:
   ```
   reloaded_booster = lgb.Booster(model_file=output_path)
   ```
3. Assert that predictions from `reloaded_booster` match predictions from `modified_booster` for all test samples within $10^{-5}$ absolute difference.
4. Assert all reloaded predictions are finite and in $[0.0, 1.0]$.

---

## 4. Evaluation Architecture: Individual-Client Diagnostics vs. Ensemble

> [!IMPORTANT]
> **Tier 1, Tier 2, and Tier 3 must all be compared using the same evaluation unit.** Individual-client diagnostic scores and three-client soft-voting ensemble scores are reported separately and are **never mixed** in a single comparison.

### 4.1 Individual-Client Diagnostic Evaluation
- **Purpose:** Inspect the effect of clamping and noise on a single booster in isolation.
- **Used for:** Stage 1 feasibility pre-check; debugging; per-client SNR and logit-shift analysis.
- **Unit:** Predictions from one client's booster on 3,264 test samples.
- **Labelling:** All individual-client metrics must be clearly labelled `"client_{k}_individual"` in output records.

### 4.2 Three-Client Sample-Weighted Soft-Voting Ensemble Evaluation
- **Purpose:** Measure federated system performance for direct comparison against Phase 4 baselines.
- **Mechanism:** $P_{\text{global}} = \sum_{k=0}^{2} w_k P_k$, where $w_k = n_k / \sum_j n_j$ (sample-count weights from partitions).
- **Applies to:** Tier 1 (untouched Phase 4 ensemble), Tier 2 (clipped zero-noise ensemble), Tier 3 (noisy ensembles).
- **Consistency requirement:** All three tiers use the **same 3,264 test samples**, the same ensemble weights $w_k$, and the same classification threshold (0.5) for every comparison.
- **Labelling:** All ensemble metrics must be clearly labelled `"ensemble_iid"` or `"ensemble_non_iid"` in output records.

### 4.3 Cross-Tier Comparison Rules
- Tier 1 vs. Tier 2 (ensemble): Measures pure clipping distortion.
- Tier 2 vs. Tier 3 (ensemble): Measures pure Gaussian noise effect at each $\epsilon$.
- Phase 4 baseline numbers (IID F1 = 82.08%, Non-IID F1 = 75.47%) are Tier 1 ensemble references. They are **read-only** and must never be recomputed or overwritten.

---

## 5. Staged Feasibility Procedure

```text
+------------------------------------------------+---------------------------------------------+
| STAGE 1a: One-Seed Smoke Test                  | STAGE 1b: Five-Seed Feasibility Test        |
+------------------------------------------------+---------------------------------------------+
| Client: 0 (IID)  Seed: 42  Epsilon: 50.0       | Client: 0 (IID)  Seeds: [42,43,44,45,46]    |
| Individual-client diagnostic only              | Epsilon: 50.0 only                          |
| Validate:                                      | Validate:                                   |
|   A. Dynamic leaf extraction OK                |   Statistical summary (mean, std, 95% CI)   |
|   B. Clamping within [-2.0, +2.0]              |   Feasibility of Stage 2 sweep              |
|   C. set_leaf_output / get_leaf_output verified|                                             |
|   D. Topology byte-for-byte preserved          | STOP & REPORT GATE                          |
|   E. Save, reload, prediction match            | Report whether noise is catastrophic or     |
|   F. Valid probabilities [0.0, 1.0]            | whether Stage 2 is scientifically useful    |
|   G. Report logit shifts and F1 honestly       |                                             |
+------------------------------------------------+---------------------------------------------+
|                                                                                              |
+----------------------------------------------------------------------------------------------+
| STAGE 2: Full Multi-Seed Federated Sweep (only after Stage 1 is reviewed and approved)      |
+----------------------------------------------------------------------------------------------+
| All 3 clients × IID + Non-IID × 5 seeds × epsilon {1.0, 5.0, 10.0, 50.0, inf}             |
| Independent client seeds: seed_k = s + k*100                                               |
| CRN: shared Z_s_k across epsilon within each client                                        |
| Output: ensemble evaluation (Tier 2 & 3) + individual-client diagnostics                  |
| Statistical: mean, std, 95% CI (paired t-test + Wilcoxon on Delta_F1 across epsilon)       |
+----------------------------------------------------------------------------------------------+
```

---

## 6. Reproducibility Metadata Schema

Every experimental run record in `results/metrics/privacy_utility_tradeoff.json` must include:

| Field | Type | Description |
|:---|:---:|:---|
| `client_id` | int | Client index (0, 1, or 2) |
| `partition_type` | str | `"iid"` or `"non_iid"` |
| `model_artifact` | str | Relative path to source `.joblib` |
| `tree_count` | int | $T$ — dynamically extracted |
| `leaves_per_tree` | list[int] | Per-tree leaf count — dynamically extracted |
| `l_total` | int | $L_{\text{total}} = \sum$ leaves_per_tree |
| `clipping_threshold` | float | $C_{\text{leaf}}$ (2.0) |
| `sensitivity_delta2` | float | $2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ |
| `nominal_epsilon` | float\|str | $\epsilon$ value; `"inf"` for zero-noise reference |
| `sigma_star` | float | Calibrated $\sigma^*$; `0.0` for $\epsilon = \infty$ |
| `delta` | float | $\delta = 10^{-5}$ |
| `seed` | int | Experiment seed $s$ |
| `client_seed` | int | Actual RNG seed used: `s + client_id * 100` |
| `test_set_identifier` | str | `"dataset/processed/test.csv (N=3264)"` |
| `evaluation_type` | str | `"stage1a_smoke"`, `"stage1b_feasibility"`, or `"stage2_full_sweep"` |
| `evaluation_unit` | str | `"client_{k}_individual"` or `"ensemble_iid"` / `"ensemble_non_iid"` |
| `tier` | str | `"tier1_untouched"`, `"tier2_clipped_zero_noise"`, or `"tier3_noisy"` |
| `accuracy` | float | Accuracy on 3,264 test samples |
| `attack_precision` | float | Precision for attack class |
| `attack_recall` | float | Recall for attack class |
| `attack_f1` | float | F1-score for attack class |
| `macro_f1` | float | Macro-averaged F1 |
| `roc_auc` | float | ROC-AUC |
| `fpr` | float | False Positive Rate |
| `fnr` | float | False Negative Rate |
| `crn_note` | str | `"CRN is experimental variance reduction within each client across epsilon values only. It is not a privacy mechanism and does not alter epsilon or delta."` |
| `scope_disclaimer` | str | `"Epsilon is a nominal noise-calibration parameter conditioned on fixed topology. This experiment does not establish model-level or record-level Differential Privacy."` |

---

## 7. Module Architecture (`privacy/`)

```text
privacy/
├── __init__.py
├── clipping.py                 # Steps A & B: dump_model traversal, dynamic L_total, clamping
├── differential_privacy.py     # Steps D & E: Gaussian solver, CRN sampling with client-indexed seeds
├── conditional_accountant.py   # Step C & metadata: dynamic sensitivity, full reproducibility record
└── privacy_evaluator.py        # Steps F-G + evaluation: set_leaf_output, save/reload, scoring
```

### Module Responsibilities (Updated for Correct API):
1. **`privacy/clipping.py`:** Calls `lgb.Booster(model_file=artifact_path)` to load from `.txt` format. Calls `booster.dump_model()`. Traverses `tree_info[t]["tree_structure"]` recursively. Extracts `(tree_id, leaf_index, leaf_value)` for every leaf. Computes `L_total = sum(leaves_per_tree)` dynamically. Returns clipped leaf list and topology verification snapshot.

2. **`privacy/differential_privacy.py`:** Implements Balle & Wang solver. Implements CRN sampling with `seed_k = s + client_id * 100`, samples `Z_s_k = numpy.random.standard_normal(L_total)` once per `(client_id, seed)`, returns all $\epsilon$-scaled perturbations from that one draw. Labels CRN explicitly in docstrings and log output.

3. **`privacy/conditional_accountant.py`:** Receives actual `leaves_per_tree` list from `clipping.py`. Computes `l_total = sum(leaves_per_tree)` and `sensitivity_delta2` dynamically. Never uses constants. Generates full metadata record including both `crn_note` and `scope_disclaimer` fixed strings.

4. **`privacy/privacy_evaluator.py`:** Clones booster via `lgb.Booster(model_str=original_booster.model_to_string())`. Applies values via `set_leaf_output()`. Verifies via `get_leaf_output()`. Saves via `save_model()`. Reloads via `lgb.Booster(model_file=...)`. Evaluates individual-client diagnostics and three-client soft-voting ensemble separately. Computes statistical summaries and paired differences.

---

## 8. Artifact Storage & Integrity Guarantees

**Strictly Preserved (Never Modified or Overwritten):**
- `models/baseline/lightgbm_baseline.joblib`
- `models/federated/iid/client_0_booster.txt`, `client_1_booster.txt`, `client_2_booster.txt`
- `models/federated/non_iid/client_0_booster.txt`, `client_1_booster.txt`, `client_2_booster.txt`
- `models/federated/iid/ensemble_meta.json`, `models/federated/non_iid/ensemble_meta.json`
- `dataset/processed/train.csv`, `test.csv`
- `results/metrics/federated_evaluation.json`

**Phase 5 New Artifacts Only:**
- `models/privacy/iid/client_{k}_eps{e}_seed{s}.txt`
- `models/privacy/non_iid/client_{k}_eps{e}_seed{s}.txt`
- `results/metrics/privacy_utility_tradeoff.json`
- `results/figures/privacy_utility_tradeoff.png`

---

## 9. Stop Condition & Approval

**No implementation code will be written or executed until the Mathematical Review (v6), this Implementation Plan (v7), and the Test Strategy (v6) have been reviewed and explicitly approved.**
