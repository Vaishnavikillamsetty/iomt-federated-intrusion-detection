"""
Focused Validation & Parity Tests for Phase 6 Step 1:
- backend/services/preprocessing_service.py
- backend/services/model_service.py

Verifies model loading/caching, strict model/input validation, feature ordering,
single/batch scoring, federated weighted probability semantics, raw vs pre-scaled
separation, and independent prediction-level parity against Phase 3 & Phase 4.
"""

import json
import math
import sys
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.model_service import (
    ENSEMBLE_DECISION_THRESHOLD,
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
    MULTI_DATASET_MODEL_IDS,
    SUPPORTED_MODEL_IDS,
    UnifiedModelService,
)
from backend.services.preprocessing_service import (
    INPUT_MODE_PRESCALED,
    INPUT_MODE_RAW,
    PreprocessingService,
)
from data_processing.cleaner import DataCleaner
from data_processing.loader import DataLoader
from federated_learning.ensemble import FederatedEnsembleEvaluator


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised by {fn.__name__}")


def _load_test_df():
    test_path = PROJECT_ROOT / "dataset" / "processed" / "test.csv"
    return pd.read_csv(test_path)


def test_01_model_loading_and_caching():
    """1. Verifies legacy and prefixed multi-dataset models load and remain cached."""
    service = UnifiedModelService()
    models_meta = service.list_models()
    assert set(models_meta.keys()) >= set(SUPPORTED_MODEL_IDS)
    assert set(models_meta.keys()) >= set(MULTI_DATASET_MODEL_IDS)

    assert models_meta[MODEL_CENTRALIZED]["artifact_paths"] == [
        str(PROJECT_ROOT / "models" / "baseline" / "lightgbm_baseline.joblib")
    ]
    assert models_meta[MODEL_FEDERATED_IID]["artifact_paths"] == [
        str(PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "iid" / "client_1_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "iid" / "client_2_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "iid" / "ensemble_meta.json"),
    ]
    assert models_meta[MODEL_FEDERATED_NON_IID]["artifact_paths"] == [
        str(PROJECT_ROOT / "models" / "federated" / "non_iid" / "client_0_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "non_iid" / "client_1_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "non_iid" / "client_2_booster.txt"),
        str(PROJECT_ROOT / "models" / "federated" / "non_iid" / "ensemble_meta.json"),
    ]

    # Object identity check across predictions confirms caching (no reloading)
    cent_ref = service.models[MODEL_CENTRALIZED].boosters[0]
    iid_refs = dict(service.models[MODEL_FEDERATED_IID].boosters)
    df_test = _load_test_df().iloc[:3]
    for mid in SUPPORTED_MODEL_IDS:
        service.predict_batch(df_test, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
    assert service.models[MODEL_CENTRALIZED].boosters[0] is cent_ref
    for cid in (0, 1, 2):
        assert service.models[MODEL_FEDERATED_IID].boosters[cid] is iid_refs[cid]


def test_02_model_identifier_validation():
    """2. Rejects unknown, empty, None, and unauthorized Phase 5 noisy model IDs."""
    service = UnifiedModelService()
    df_test = _load_test_df().iloc[:2]
    for bad_id in ("", None, "unknown_model", "privacy_eps50", "federated_iid_noisy", 123):
        _assert_raises(ValueError, service.validate_model_id, bad_id)
        _assert_raises(ValueError, service.predict_batch, df_test, model_id=bad_id, input_mode=INPUT_MODE_PRESCALED)


def test_03_correct_feature_ordering():
    """3. Reversed/permuted feature columns yield identical predictions via canonical feature alignment."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    fcols = service.feature_columns
    sample = df_test[fcols].iloc[:25].copy()
    shuffled = sample[list(reversed(fcols))].copy()

    for mid in SUPPORTED_MODEL_IDS:
        out_orig = service.predict_batch(sample, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        out_shuf = service.predict_batch(shuffled, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        p_orig = [p["attack_probability"] for p in out_orig["predictions"]]
        p_shuf = [p["attack_probability"] for p in out_shuf["predictions"]]
        np.testing.assert_allclose(p_orig, p_shuf, atol=1e-15, rtol=0.0)


def test_04_single_record_prediction():
    """4. Tests single-record prediction in both prescaled and raw_wustl (including port alias on 1 row)."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    rec_prescaled = df_test[service.feature_columns].iloc[0].to_dict()

    for mid in SUPPORTED_MODEL_IDS:
        res = service.predict_record(rec_prescaled, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        assert res["model_id"] == mid
        assert res["input_mode"] == INPUT_MODE_PRESCALED
        assert res["predicted_label"] in (0, 1)
        assert res["predicted_class"] == ("Attack" if res["predicted_label"] == 1 else "Normal")
        assert isinstance(res["is_intrusion"], bool)
        assert 0.0 <= res["attack_probability"] <= 1.0
        assert res["inference_latency_ms"] >= 0.0

    # Single raw record with port alias 'fido' must NOT crash with single-row median NaN IntCastingNaNError
    raw_df = DataLoader().load_wustl_raw()
    raw_rec = raw_df.iloc[0].to_dict()
    raw_rec["Sport"] = "fido"
    res_raw = service.predict_record(raw_rec, model_id=MODEL_FEDERATED_IID, input_mode=INPUT_MODE_RAW)
    assert res_raw["predicted_label"] in (0, 1)
    assert 0.0 <= res_raw["attack_probability"] <= 1.0


def test_05_batch_prediction():
    """5. Batch list-of-dicts and DataFrame predictions match individual single-record scoring."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    batch_df = df_test[service.feature_columns].iloc[:10]
    batch_list = batch_df.to_dict(orient="records")

    for mid in SUPPORTED_MODEL_IDS:
        out_df = service.predict_batch(batch_df, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        out_list = service.predict_batch(batch_list, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        assert out_df["num_samples"] == 10
        assert out_df["inference_latency_ms"] >= 0.0
        assert out_df["latency_ms_per_sample"] >= 0.0

        for idx in range(10):
            single = service.predict_record(batch_list[idx], model_id=mid, input_mode=INPUT_MODE_PRESCALED)
            assert out_df["predictions"][idx]["predicted_label"] == single["predicted_label"]
            assert out_list["predictions"][idx]["predicted_label"] == single["predicted_label"]
            assert abs(out_df["predictions"][idx]["attack_probability"] - single["attack_probability"]) <= 1e-15


def test_06_federated_weighted_probability_calculation():
    """6. Validates ensemble weights against ensemble_meta.json and verifies sum(w_k * P_k) + 0.5 threshold."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    batch_df = df_test[service.feature_columns].iloc[:50]

    for mid, subdir in ((MODEL_FEDERATED_IID, "iid"), (MODEL_FEDERATED_NON_IID, "non_iid")):
        with open(PROJECT_ROOT / "models" / "federated" / subdir / "ensemble_meta.json", "r") as f:
            meta = json.load(f)
        weights = service.get_ensemble_weights(mid)
        for cid in (0, 1, 2):
            assert abs(weights[cid] - float(meta["client_weights"][str(cid)])) <= 1e-12
        assert abs(sum(weights.values()) - 1.0) <= 1e-6

        out = service.predict_batch(batch_df, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        for item in out["predictions"]:
            cprobs = item["client_probabilities"]
            expected_p = sum(weights[cid] * cprobs[str(cid)] for cid in (0, 1, 2))
            assert abs(item["attack_probability"] - expected_p) <= 1e-12
            assert item["predicted_label"] == (1 if expected_p >= ENSEMBLE_DECISION_THRESHOLD else 0)


def test_07_invalid_feature_rejection():
    """7. Rejects invalid extra columns, unknown Flgs, bad Sport, NaN/Inf, booleans, and wrong input_mode."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    valid_prescaled = df_test[service.feature_columns].iloc[0].to_dict()
    raw_df = DataLoader().load_wustl_raw()
    valid_raw = raw_df.iloc[0].to_dict()

    # Unknown / wrong input_mode
    _assert_raises(ValueError, service.predict_record, valid_prescaled, MODEL_CENTRALIZED, "guess")
    _assert_raises(ValueError, service.predict_record, valid_prescaled, MODEL_CENTRALIZED, None)

    # Extra invalid feature (prescaled & raw)
    bad_extra_pre = dict(valid_prescaled, Header_Length=12.0)
    bad_extra_raw = dict(valid_raw, Weight=1.0)
    _assert_raises(ValueError, service.predict_record, bad_extra_pre, MODEL_CENTRALIZED, INPUT_MODE_PRESCALED)
    _assert_raises(ValueError, service.predict_record, bad_extra_raw, MODEL_CENTRALIZED, INPUT_MODE_RAW)

    # Unknown categorical Flgs (no silent classes_[0] fallback)
    bad_flgs = dict(valid_raw, Flgs="UNKNOWN_FLAG")
    _assert_raises(ValueError, service.predict_record, bad_flgs, MODEL_CENTRALIZED, INPUT_MODE_RAW)

    # Invalid/out-of-range Sport
    bad_sport_str = dict(valid_raw, Sport="not_a_port")
    bad_sport_range = dict(valid_raw, Sport=70000)
    _assert_raises(ValueError, service.predict_record, bad_sport_str, MODEL_CENTRALIZED, INPUT_MODE_RAW)
    _assert_raises(ValueError, service.predict_record, bad_sport_range, MODEL_CENTRALIZED, INPUT_MODE_RAW)

    # NaN / Inf / boolean in numeric features
    bad_nan = dict(valid_prescaled, Temp=float("nan"))
    bad_inf = dict(valid_prescaled, Temp=float("inf"))
    bad_bool = dict(valid_prescaled, Temp=True)
    _assert_raises(ValueError, service.predict_record, bad_nan, MODEL_CENTRALIZED, INPUT_MODE_PRESCALED)
    _assert_raises(ValueError, service.predict_record, bad_inf, MODEL_CENTRALIZED, INPUT_MODE_PRESCALED)
    _assert_raises(ValueError, service.predict_record, bad_bool, MODEL_CENTRALIZED, INPUT_MODE_PRESCALED)


def test_08_missing_feature_rejection():
    """8. Rejects missing required features rather than silently zero-padding."""
    service = UnifiedModelService()
    df_test = _load_test_df()
    valid_pre = df_test[service.feature_columns].iloc[0].to_dict()
    raw_df = DataLoader().load_wustl_raw()
    valid_raw = raw_df.iloc[0].to_dict()

    for drop_col in ("Temp", "Flgs", "Sport", "Rate"):
        missing_pre = {k: v for k, v in valid_pre.items() if k != drop_col}
        missing_raw = {k: v for k, v in valid_raw.items() if k != drop_col}
        _assert_raises(ValueError, service.predict_record, missing_pre, MODEL_FEDERATED_IID, INPUT_MODE_PRESCALED)
        _assert_raises(ValueError, service.predict_record, missing_raw, MODEL_FEDERATED_IID, INPUT_MODE_RAW)


def test_09_and_10_raw_preprocessing_and_no_double_scaling():
    """
    9 & 10. Reproduces the exact Phase 2 train/test split raw test rows through 'raw_wustl'
    and verifies exact parity with 'prescaled_processed' test.csv (proving single scaling and
    preventing double scaling). Also verifies passing pre-scaled data into 'raw_wustl' fails.
    """
    service = UnifiedModelService()
    prep = service.preprocessor

    # Reconstruct the exact Phase 2 test split rows from raw WUSTL CSV (read-only)
    raw_df = DataLoader().load_wustl_raw()
    cleaned_raw, _ = DataCleaner().clean(raw_df)
    y_multi = cleaned_raw["Attack Category"].map({"normal": 0, "Spoofing": 1, "Data Alteration": 2}).astype(int)
    _, raw_idx_test = train_test_split(
        raw_df.index, test_size=0.20, stratify=y_multi, random_state=42
    )
    raw_test_df = raw_df.loc[raw_idx_test].reset_index(drop=True)
    processed_test_df = _load_test_df().reset_index(drop=True)
    assert len(raw_test_df) == len(processed_test_df) == 3264

    X_from_raw = prep.preprocess(raw_test_df, input_mode=INPUT_MODE_RAW).reset_index(drop=True)
    X_from_pre = prep.preprocess(processed_test_df, input_mode=INPUT_MODE_PRESCALED).reset_index(drop=True)

    # Raw preprocessing must match dataset/processed/test.csv identically!
    max_scale_diff = float(np.max(np.abs(X_from_raw.to_numpy() - X_from_pre.to_numpy())))
    assert max_scale_diff <= 1e-12, f"Raw-to-prescaled preprocessing drift: {max_scale_diff}"

    # Verify feeding prescaled test.csv into raw_wustl fails loudly (non-categorical Flgs float)
    _assert_raises(ValueError, prep.preprocess, processed_test_df.iloc[:5], INPUT_MODE_RAW)
    # Verify feeding raw WUSTL into prescaled_processed fails loudly (string Flgs)
    _assert_raises(ValueError, prep.preprocess, raw_test_df.iloc[:5], INPUT_MODE_PRESCALED)


def test_11_reproducibility_and_phase3_phase4_prediction_parity():
    """
    11. Verifies prediction reproducibility and exact sample-by-sample prediction & probability
    parity across ALL 3,264 test samples against authoritative Phase 3 & Phase 4 implementations.
    """
    service = UnifiedModelService()
    df_test = _load_test_df()
    X_test = df_test[service.feature_columns].copy()

    # Reproducibility across repeated calls
    for mid in SUPPORTED_MODEL_IDS:
        r1 = service.predict_batch(X_test.iloc[:100], model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        r2 = service.predict_batch(X_test.iloc[:100], model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        p1 = np.array([x["attack_probability"] for x in r1["predictions"]])
        p2 = np.array([x["attack_probability"] for x in r2["predictions"]])
        assert np.array_equal(p1, p2)

    # --- Phase 3 Centralized Parity (3,264 samples) ---
    baseline_art = joblib.load(PROJECT_ROOT / "models" / "baseline" / "lightgbm_baseline.joblib")
    p3_model = baseline_art["model"]
    p3_preds = np.asarray(p3_model.predict(X_test), dtype=int)
    p3_probs = np.asarray(p3_model.predict_proba(X_test)[:, 1], dtype=np.float64)

    svc_cent = service.predict_batch(df_test, model_id=MODEL_CENTRALIZED, input_mode=INPUT_MODE_PRESCALED)
    svc_cent_preds = np.array([x["predicted_label"] for x in svc_cent["predictions"]], dtype=int)
    svc_cent_probs = np.array([x["attack_probability"] for x in svc_cent["predictions"]], dtype=np.float64)
    assert np.array_equal(svc_cent_preds, p3_preds)
    assert float(np.max(np.abs(svc_cent_probs - p3_probs))) <= 1e-12

    # --- Phase 4 Federated Parity (3,264 samples via FederatedEnsembleEvaluator semantics) ---
    fed_eval = FederatedEnsembleEvaluator()
    for mid, subdir in ((MODEL_FEDERATED_IID, "iid"), (MODEL_FEDERATED_NON_IID, "non_iid")):
        with open(PROJECT_ROOT / "models" / "federated" / subdir / "ensemble_meta.json", "r") as f:
            meta = json.load(f)
        raw_w = {int(k): float(v) for k, v in meta["client_weights"].items()}
        boosters = {
            cid: lgb.Booster(model_file=str(PROJECT_ROOT / "models" / "federated" / subdir / f"client_{cid}_booster.txt"))
            for cid in (0, 1, 2)
        }
        # Exact reference calculation from federated_learning/ensemble.py
        tot_w = sum(raw_w.values())
        norm_w = {cid: w / tot_w for cid, w in raw_w.items()}
        ref_probs = np.zeros(len(fed_eval.X_test), dtype=np.float64)
        for cid in (0, 1, 2):
            ref_probs += norm_w[cid] * boosters[cid].predict(fed_eval.X_test)
        ref_preds = (ref_probs >= 0.5).astype(int)

        svc_out = service.predict_batch(df_test, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
        svc_preds = np.array([x["predicted_label"] for x in svc_out["predictions"]], dtype=int)
        svc_probs = np.array([x["attack_probability"] for x in svc_out["predictions"]], dtype=np.float64)

        assert np.array_equal(svc_preds, ref_preds), f"Label mismatch vs Phase 4 for {mid}"
        max_p_diff = float(np.max(np.abs(svc_probs - ref_probs)))
        assert max_p_diff <= 1e-12, f"Probability mismatch vs Phase 4 for {mid}: {max_p_diff}"


def test_12_multi_dataset_validation_and_multiclass_inference():
    """12. Validates dataset-prefixed binary/multiclass inference and rejects mismatched schemas."""
    service = UnifiedModelService()
    ds_ecu = json.loads((PROJECT_ROOT / "results" / "metrics" / "datasets" / "ecu_ioht.json").read_text())
    ds_cic = json.loads((PROJECT_ROOT / "results" / "metrics" / "datasets" / "ciciomt2024.json").read_text())

    ecu_rec = ds_ecu["sample_records"]["attack"]
    cic_rec = ds_cic["sample_records"]["attack"]

    res_ecu = service.predict_record(ecu_rec, model_id="ecu_ioht__multiclass__federated_iid", input_mode="raw_dataset")
    assert res_ecu["dataset_id"] == "ecu_ioht"
    assert res_ecu["task_type"] == "multiclass"
    assert isinstance(res_ecu["class_probabilities"], dict)
    assert abs(sum(res_ecu["class_probabilities"].values()) - 1.0) <= 1e-5

    res_cic = service.predict_record(cic_rec, model_id="ciciomt2024__multiclass__federated_non_iid", input_mode="raw_dataset")
    assert res_cic["dataset_id"] == "ciciomt2024"
    assert res_cic["task_type"] == "multiclass"
    assert isinstance(res_cic["class_probabilities"], dict)

    # Cross-dataset feature mismatch & raw_wustl mode misuse must raise ValueError
    _assert_raises(ValueError, service.predict_record, ecu_rec, model_id="federated_iid", input_mode=INPUT_MODE_PRESCALED)
    _assert_raises(ValueError, service.predict_record, cic_rec, model_id="ecu_ioht__centralized_baseline", input_mode="raw_dataset")
    _assert_raises(ValueError, service.predict_record, ecu_rec, model_id="ecu_ioht__centralized_baseline", input_mode=INPUT_MODE_RAW)


if __name__ == "__main__":
    tests = [
        ("T01", test_01_model_loading_and_caching),
        ("T02", test_02_model_identifier_validation),
        ("T03", test_03_correct_feature_ordering),
        ("T04", test_04_single_record_prediction),
        ("T05", test_05_batch_prediction),
        ("T06", test_06_federated_weighted_probability_calculation),
        ("T07", test_07_invalid_feature_rejection),
        ("T08", test_08_missing_feature_rejection),
        ("T09_T10", test_09_and_10_raw_preprocessing_and_no_double_scaling),
        ("T11", test_11_reproducibility_and_phase3_phase4_prediction_parity),
        ("T12", test_12_multi_dataset_validation_and_multiclass_inference),
    ]
    for tid, fn in tests:
        fn()
        print(f"[PASS] {tid}: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} Phase 6 Step 1 model-service tests passed!")


def test_load_booster_tolerates_windows_line_endings(tmp_path):
    """A model checked out with CRLF line endings on Windows must still load."""
    from backend.services.model_loader import load_booster

    src = PROJECT_ROOT / "models" / "federated" / "iid" / "client_0_booster.txt"
    crlf = tmp_path / "crlf_booster.txt"
    crlf.write_bytes(src.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    original = load_booster(src)
    converted = load_booster(crlf)
    assert converted.num_trees() == original.num_trees()
    assert converted.model_to_string() == original.model_to_string()
