# Phase 5 Implementation Plan (v6): Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis

**Project:** Federated Learning using LightGBM and Flower Framework for Real-time Intrusion Detection in IoMT  
**Document Type:** Revised Technical Implementation Proposal (v6)  
**Date:** November 30, 2026  
**Status:** Dynamic Leaf Count, Exact Procedures, Epsilon-Infinity Defined, CRN Clarified, Full Reproducibility Metadata — Awaiting Final Approval  

---

## Revision History

| Version | Key Changes |
| :---: | :--- |
| v4 | Conditional sensitivity; SNR reality; withdrawn parallel composition claim. |
| v5 | Scaler coupling documented; CRN introduced; conditional accountant renamed. |
| **v6** | **Dynamic leaf count extraction; exact leaf-extraction/perturbation/reconstruction procedure; all three Phase 4 booster trees and leaf counts validated; $\epsilon=\infty$ explicitly defined; CRN clarified as experimental pairing only; full reproducibility metadata schema.** |

---

## 1. Project Framing & Scope Disclaimers

### 1.1 Formal Classification
> **"Empirical Leaf-Value Clipping and Gaussian Perturbation for Privacy-Utility Analysis"**

- **Nominal Epsilon:** $\epsilon$ is a **nominal noise-calibration parameter** derived from the Analytical Gaussian Mechanism conditioned on fixed public tree topology. It is **not** an unconditional model-level DP guarantee.
- **No Formal Model-Level DP:** LightGBM tree structures, split features, and thresholds are learned from private data. This mechanism **DOES NOT establish record-level DP for the complete released model**.
- **Conditional Sensitivity Bound:** $\Delta_2 \le 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ is valid **strictly conditioned on identical fixed tree topology and fixed vector dimension $L_{\text{total}}$**. It does not close information leakage through data-dependent split decisions.
- **Record-Level Only:** Protects individual network-flow records. Does **not** provide patient-level privacy.
- **No Predetermined F1 Claims:** No speculative metric ranges are stated. Empirical outcomes will be reported transparently.

---

## 2. Booster Validation: Actual Tree & Leaf Counts

Before computing any sensitivity values, all six Phase 4 client boosters (IID and Non-IID) must be validated at implementation time. The figures below are empirically observed and recorded; they must be **re-verified dynamically** when the implementation runs.

| Artifact Path | Partition | Client | Trees ($T$) | Leaves/Tree | $L_{\text{total}}$ | Leaf Min | Leaf Max | Leaf Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `models/federated/iid/client_0.joblib` | IID | 0 | 150 | 31 | **4,650** | -0.237 | +0.175 | 0.050 |
| `models/federated/iid/client_1.joblib` | IID | 1 | 150 | 31 | **4,650** | -0.394 | +0.160 | 0.052 |
| `models/federated/iid/client_2.joblib` | IID | 2 | 150 | 31 | **4,650** | -0.107 | +0.185 | 0.051 |
| `models/federated/non_iid/client_0.joblib` | Non-IID | 0 | TBV* | TBV | TBV | TBV | TBV | TBV |
| `models/federated/non_iid/client_1.joblib` | Non-IID | 1 | TBV | TBV | TBV | TBV | TBV | TBV |
| `models/federated/non_iid/client_2.joblib` | Non-IID | 2 | TBV | TBV | TBV | TBV | TBV | TBV |

*TBV = To Be Validated dynamically at implementation time.*

**Validation rule:** If any booster has $L_{\text{total}}$ different from 4,650, the sensitivity $\Delta_2$ must be recomputed using the actual value. The implementation must **never hard-code 4,650**.

---

## 3. Exact Leaf Extraction, Clipping, Perturbation & Reconstruction Procedure

This section specifies the exact technical steps for each operation. These are planning-level specifications, not executable code.

### 3.1 Step A: Leaf Extraction
1. Load the client booster: `booster = joblib.load(artifact_path)`.
2. Export the booster model as a JSON string: `model_str = booster.model_to_string()`.
3. Parse `model_str` as a Python dict: `model_dict = json.loads(model_str)`.
4. Navigate to `model_dict["tree_info"]` — a list of $T$ tree dictionaries.
5. For each tree $t$, recursively traverse the tree structure:
   - Internal nodes have keys `"split_index"`, `"split_feature"`, `"threshold"`, `"left_child"`, `"right_child"`.
   - Terminal (leaf) nodes have key `"leaf_value"`.
6. Collect all `"leaf_value"` floats in traversal order into a flat list $\mathbf{v}_{\text{raw}} \in \mathbb{R}^{L_{\text{total}}}$.
7. Record the **path** (tree index, node index) for each extracted leaf to enable exact write-back.
8. Compute $L_{\text{total}} = \text{len}(\mathbf{v}_{\text{raw}})$ **dynamically** and assert it equals $T \times L$ before proceeding.

### 3.2 Step B: Leaf Clamping
1. Apply element-wise symmetric clamping:
   $$\tilde{v}_l = \max(-C_{\text{leaf}}, \min(C_{\text{leaf}}, v_l)) \quad \forall l \in \{1, \dots, L_{\text{total}}\}$$
   with $C_{\text{leaf}} = 2.0$.
2. Assert $\max_l |\tilde{v}_l| \le C_{\text{leaf}}$ (zero violations).
3. Assert that all keys other than `"leaf_value"` in every tree node are **unchanged** (topology invariance check).
4. Record clipping statistics: count of values changed, maximum magnitude before and after clamping.

### 3.3 Step C: Sensitivity Calculation
Compute dynamically from actual $L_{\text{total}}$:
$$\Delta_2 = 2 \times C_{\text{leaf}} \times \sqrt{L_{\text{total}}}$$
Record this value in the reproducibility metadata before any noise is generated.

### 3.4 Step D: Gaussian Noise Calibration (Analytical Gaussian Mechanism)
For each nominal $\epsilon \in \{1.0, 5.0, 10.0, 50.0\}$ and $\delta = 10^{-5}$:
1. Solve for $\sigma^*(\Delta_2, \epsilon, \delta)$ using `scipy.optimize.brentq` on the Balle & Wang (2018) equation:
   $$\Phi\!\left(\frac{\Delta_2}{2\sigma} - \frac{\epsilon\sigma}{\Delta_2}\right) - e^\epsilon \Phi\!\left(-\frac{\Delta_2}{2\sigma} - \frac{\epsilon\sigma}{\Delta_2}\right) = \delta$$
2. Verify solver convergence: residual $|f(\sigma^*) - \delta| \le 10^{-6}$.
3. Record $\sigma^*$ in the reproducibility metadata.

**$\epsilon = \infty$ definition:** Set $\sigma^* = 0.0$ (zero noise injection). This is the Tier 2 clipped zero-noise reference and serves as the experimental baseline for measuring the pure effect of Gaussian noise. It does not represent a privacy regime.

### 3.5 Step E: Common Random Numbers (CRN) Perturbation

> [!NOTE]
> **CRN is an experimental variance-reduction technique, not a privacy mechanism.** It is used to isolate the effect of noise magnitude from random variation in noise direction when comparing different $\epsilon$ levels. It provides no privacy protection and does not alter $(\epsilon, \delta)$ parameters.

For each seed $s \in \{42, 43, 44, 45, 46\}$:
1. Set `numpy.random.seed(s)`.
2. Sample the base standard Gaussian vector: $\mathbf{Z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{L_{\text{total}}})$.
3. For each $\epsilon$ (including $\infty$, where $\sigma^* = 0$), compute:
   $$\mathbf{\xi}_{\epsilon, s} = \sigma^*(\epsilon) \cdot \mathbf{Z}_s$$
4. The same $\mathbf{Z}_s$ must be used for all $\epsilon$ values under seed $s$ without re-sampling.
5. Perturbed leaf vector: $\mathbf{v}_{\epsilon, s} = \tilde{\mathbf{v}} + \mathbf{\xi}_{\epsilon, s}$

### 3.6 Step F: Booster Reconstruction
1. Write $\mathbf{v}_{\epsilon, s}$ back into `model_dict["tree_info"]` by traversing each tree and writing each leaf value at the same path recorded in Step A.
2. Assert that all internal split node fields (`"split_feature"`, `"threshold"`, `"split_index"`, `"left_child"`, `"right_child"`) are **byte-for-byte identical** to the original.
3. Serialize the modified dict back to a JSON string: `new_model_str = json.dumps(model_dict)`.
4. Load the reconstructed booster: `private_booster = lgb.Booster(model_str=new_model_str)`.
5. Assert the reconstructed booster produces valid predictions (no NaN/Inf; all probabilities in $[0.0, 1.0]$).

---

## 4. Reproducibility Metadata Schema

Every experimental run must record the following fields in `results/metrics/privacy_utility_tradeoff.json`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `client_id` | int | Client index (0, 1, or 2) |
| `partition_type` | str | `"iid"` or `"non_iid"` |
| `model_artifact` | str | Relative path to source `.joblib` file |
| `tree_count` | int | $T$ — dynamically extracted from booster |
| `leaves_per_tree` | int or list[int] | $L$ per tree — dynamically extracted |
| `l_total` | int | $L_{\text{total}}$ — dynamically computed sum |
| `clipping_threshold` | float | $C_{\text{leaf}}$ (always $2.0$ unless varied) |
| `sensitivity_delta2` | float | $\Delta_2 = 2 C_{\text{leaf}} \sqrt{L_{\text{total}}}$ |
| `nominal_epsilon` | float or str | Nominal $\epsilon$ value; `"inf"` for zero-noise reference |
| `sigma_star` | float | Calibrated $\sigma^*$ from Analytical Gaussian solver; $0.0$ for $\epsilon = \infty$ |
| `delta` | float | $\delta$ value used in noise calibration ($10^{-5}$) |
| `seed` | int | Noise seed used for $\mathbf{Z}_s$ |
| `test_set_identifier` | str | `"dataset/processed/test.csv (N=3264)"` |
| `evaluation_type` | str | `"stage1_feasibility"` or `"stage2_full_sweep"` |
| `tier` | str | `"tier1_untouched"`, `"tier2_clipped_zero_noise"`, or `"tier3_noisy"` |
| `accuracy` | float | Accuracy on 3,264 test samples |
| `attack_precision` | float | Precision for attack class |
| `attack_recall` | float | Recall for attack class |
| `attack_f1` | float | F1-score for attack class |
| `macro_f1` | float | Macro-averaged F1-score |
| `roc_auc` | float | ROC-AUC |
| `fpr` | float | False Positive Rate |
| `fnr` | float | False Negative Rate |
| `crn_note` | str | Fixed string: `"CRN is experimental variance reduction only, not a privacy mechanism"` |
| `scope_disclaimer` | str | Fixed string: `"Epsilon is a nominal noise-calibration parameter conditioned on fixed topology. This experiment does not establish model-level Differential Privacy."` |

---

## 5. Module Architecture (`privacy/`)

```text
privacy/
├── __init__.py
├── clipping.py                 # Steps A & B: dynamic leaf extraction, clamping, topology verification
├── differential_privacy.py     # Steps D & E: Analytical Gaussian solver, CRN perturbation generation
├── conditional_accountant.py   # Step C & metadata: sensitivity calculation, reproducibility record
└── privacy_evaluator.py        # Steps F + evaluation: booster reconstruction, scoring, staged procedure
```

### Module Responsibilities (Updated):
1. **`privacy/clipping.py`:**
   - Dynamically extracts all leaf values from the booster JSON representation.
   - Computes $L_{\text{total}}$ from actual booster structure; never uses a hard-coded constant.
   - Applies element-wise clamping and verifies topology invariance.
   - Returns: clipped leaf vector, $L_{\text{total}}$, leaf path mapping, clipping statistics.

2. **`privacy/differential_privacy.py`:**
   - Implements Balle & Wang (2018) solver via `scipy.optimize.brentq`.
   - Implements CRN sampling: given seed $s$ and clipped vector dimension $L_{\text{total}}$, samples $\mathbf{Z}_s$ once and returns $\sigma^*(\epsilon) \cdot \mathbf{Z}_s$ for all specified $\epsilon$ values.
   - Explicitly labels CRN as an experimental pairing technique in docstrings and log output.

3. **`privacy/conditional_accountant.py`:**
   - Records one entry per experimental run using the full metadata schema above.
   - Computes $\Delta_2$ dynamically from the actual $L_{\text{total}}$ provided by `clipping.py`.
   - Generates and embeds scope disclaimer and CRN note in every output record.
   - Does **not** claim or compute a global system-level DP budget.

4. **`privacy/privacy_evaluator.py`:**
   - Implements the Staged Feasibility Procedure (Stage 1 and Stage 2).
   - Writes reconstructed boosters to `models/privacy/` without touching originals.
   - Computes full metric suite, statistical summaries (mean, std, 95% CI), and paired differences.
   - Saves the full metadata-annotated JSON to `results/metrics/privacy_utility_tradeoff.json`.

---

## 6. Staged Feasibility Procedure

```text
+---------------------------------------+----------------------------------------------+
| STAGE 1: Feasibility Pre-Check        | STAGE 2: Full Multi-Seed Sweep               |
+---------------------------------------+----------------------------------------------+
| Client: 0 (IID)  Seed: 42             | All 3 clients, IID + Non-IID                 |
| Epsilon: 50.0  (sigma* = 40.85)        | Seeds: [42, 43, 44, 45, 46] via CRN          |
| Validate:                             | Epsilon: {1.0, 5.0, 10.0, 50.0, inf}        |
|   A. Dynamic leaf count matches 4,650 | Ensemble: sample-weighted soft voting        |
|   B. Clamping within [-2.0, +2.0]     | Statistical: mean, std, 95% CI, paired tests |
|   C. Topology byte-for-byte preserved | Full metadata schema recorded per run        |
|   D. Probabilities in [0.0, 1.0]      | Saves JSON + PNG figure                      |
|   E. SNR, logit shifts, empirical F1  |                                              |
| -> STOP & REPORT GATE                 | Only after Stage 1 reviewed and approved     |
+---------------------------------------+----------------------------------------------+
```

### Stage 1 Checklist:
1. Load `models/federated/iid/client_0.joblib`.
2. Dynamically validate: $T = 150$, $L = 31$, $L_{\text{total}} = 4{,}650$, $\Delta_2 = 272.76$.
3. Clamp leaves, verify topology invariance.
4. Compute $\sigma^* = 40.85$ for $\epsilon = 50.0$.
5. Sample $\mathbf{Z}_{42}$ under `numpy.random.seed(42)`, form $\mathbf{v}_{50, 42}$.
6. Reconstruct booster, assert inference validity.
7. Evaluate on `dataset/processed/test.csv` (3,264 samples).
8. Record all metadata fields. Report empirical findings.

---

## 7. Artifact Storage & Integrity Guarantees

**Strictly Preserved (Never Modified):**
- `models/baseline/lightgbm_baseline.joblib`
- `models/federated/iid/client_{0,1,2}.joblib`
- `models/federated/non_iid/client_{0,1,2}.joblib`
- `dataset/processed/train.csv`, `test.csv`
- `results/metrics/federated_evaluation.json`

**Phase 5 New Artifacts:**
- `models/privacy/iid/client_{0,1,2}_eps{e}_seed{s}.joblib`
- `models/privacy/non_iid/client_{0,1,2}_eps{e}_seed{s}.joblib`
- `results/metrics/privacy_utility_tradeoff.json`
- `results/figures/privacy_utility_tradeoff.png`

---

## 8. Stop Condition & Approval

**No implementation code will be written or executed until the Mathematical Review (v5), this Implementation Plan (v6), and the Test Strategy (v5) have been reviewed and explicitly approved.**
