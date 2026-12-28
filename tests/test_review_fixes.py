"""
Regression tests for the problems found in the December 2026 project review:
wrong input rejected, login limit, readable API errors, privacy-model defaults,
the test-only replay file and unpredictable DP noise.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.schemas.replay import ReplayStartRequest  # noqa: E402
from backend.services.auth import LoginRateLimiter  # noqa: E402
from backend.services.model_service import UnifiedModelService  # noqa: E402

DP_MODEL = "wustl_ehms__fedlgbm_secagg_dp"
RAW_CSV = PROJECT_ROOT / "dataset" / "raw" / "WUSTL_EHMS_2020" / "wustl-ehms-2020_with_attacks_categories.csv"
RAW_TEST_CSV = PROJECT_ROOT / "dataset" / "processed" / "wustl_raw_test.csv"


@pytest.fixture(scope="module")
def service():
    return UnifiedModelService()


@pytest.fixture(scope="module")
def raw_record(service):
    return pd.read_csv(RAW_TEST_CSV, nrows=1)[service.feature_columns].iloc[0].to_dict()


def test_scaled_input_is_rejected_by_raw_feature_models(service):
    scaled = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "test.csv", nrows=5)
    for model_id in (DP_MODEL, "wustl_ehms__fedlgbm_secagg", "wustl_ehms__multiclass__fedlgbm_secagg_dp"):
        with pytest.raises(ValueError, match="raw feature values"):
            service.predict_batch(scaled, model_id, "prescaled_processed")
    assert service.predict_batch(scaled, "federated_iid", "prescaled_processed")["num_samples"] == 5


def test_unknown_column_is_rejected_but_known_capture_columns_are_allowed(service, raw_record):
    service.predict_record({**raw_record, "SrcAddr": "10.0.1.172", "Label": 0}, DP_MODEL, "raw_wustl")
    with pytest.raises(ValueError, match="NotAFeature"):
        service.predict_record({**raw_record, "NotAFeature": 1}, DP_MODEL, "raw_wustl")


@pytest.mark.parametrize("port", [70000, -1, 1.5, True, "abc"])
def test_port_check_is_the_same_for_old_and_new_models(service, raw_record, port):
    for model_id in ("federated_iid", DP_MODEL):
        with pytest.raises(ValueError):
            service.predict_record({**raw_record, "Sport": port}, model_id, "raw_wustl")


def test_very_large_number_returns_400(service, raw_record):
    import asyncio
    from types import SimpleNamespace

    from backend.routes.predictions import predict_single
    from backend.schemas.prediction import SinglePredictionRequest

    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(inference_coordinator=service)))
    for model_id in ("federated_iid", DP_MODEL):
        payload = SinglePredictionRequest(
            model_id=model_id, input_mode="raw_wustl", features={**raw_record, "SrcLoad": 10**400}
        )
        with pytest.raises(HTTPException) as err:
            asyncio.run(predict_single(payload, request))
        assert err.value.status_code == 400


def test_login_limiter_blocks_after_five_failures_and_recovers():
    now = [0.0]
    limiter = LoginRateLimiter(clock=lambda: now[0])
    for _ in range(5):
        assert limiter.begin("1.2.3.4", "a@x.local") == 0
    assert limiter.begin("1.2.3.4", "A@x.local ") > 0
    assert limiter.begin("1.2.3.4", "b@x.local") == 0, "another account is not blocked"
    assert limiter.begin("5.6.7.8", "a@x.local") == 0, "another address is not blocked"
    now[0] = 60.0
    assert limiter.begin("1.2.3.4", "a@x.local") == 0


def test_login_limiter_success_clears_failures_and_address_limit_applies():
    limiter = LoginRateLimiter(clock=lambda: 0.0)
    for _ in range(100):
        assert limiter.begin("1.2.3.4", "a@x.local") == 0
        limiter.succeeded("1.2.3.4", "a@x.local")
    allowed = sum(limiter.begin("1.2.3.4", f"user{i}@x.local") == 0 for i in range(100))
    assert allowed == 30


def test_replay_defaults_to_privacy_model_on_unseen_rows():
    req = ReplayStartRequest()
    assert (req.model_id, req.source_dataset, req.input_mode) == (DP_MODEL, "wustl_raw_test", "raw_wustl")
    with pytest.raises(ValidationError):
        ReplayStartRequest(source_dataset="wustl_processed_test", input_mode="prescaled_processed")


def test_raw_test_file_holds_only_the_unseen_test_rows():
    from data_processing.make_raw_test_split import raw_test_rows
    from federated_learning.fl_data import build_dataset

    saved = pd.read_csv(RAW_TEST_CSV, dtype=str, keep_default_na=False)
    expected = raw_test_rows().reset_index(drop=True)
    pd.testing.assert_frame_equal(saved, expected)
    prepared, _ = build_dataset("wustl_ehms")
    assert len(saved) == len(prepared.X_test) == 3264
    j = prepared.features.index("SrcLoad")
    # Same rows as the split the served models were tested on.
    np.testing.assert_array_equal(
        np.sort(saved["SrcLoad"].astype(np.float32)), np.sort(prepared.X_test[:, j])
    )


def test_sample_attack_on_the_website_is_detected_by_every_wustl_model(service):
    import re

    text = (PROJECT_ROOT / "frontend" / "src" / "pages" / "PredictPage.tsx").read_text(encoding="utf-8")

    def sample(name):
        body = re.search(rf"const {name}: FeatureObject = \{{(.*?)\n\}};", text, re.S).group(1)
        out = {}
        for key, value in re.findall(r"^\s*(\w+): (.+),$", body, re.M):
            out[key] = value.strip('"') if value.startswith('"') else float(value)
        return out

    def label(name, model_id, mode="raw_wustl"):
        return service.predict_record(sample(name), model_id, mode)["predicted_label"]

    old = ("centralized_baseline", "federated_iid", "federated_non_iid")
    for model_id in old + (DP_MODEL, "wustl_ehms__fedlgbm_secagg"):
        assert label("SAMPLE_RAW_ATTACK", model_id) == 1, model_id
        assert label("SAMPLE_RAW_NORMAL", model_id) == 0, model_id
    for model_id in old:
        assert label("SAMPLE_PRESCALED_ATTACK", model_id, "prescaled_processed") == 1, model_id
    assert label("SAMPLE_RAW_MISSED_ATTACK", DP_MODEL) == 0


def test_dp_noise_differs_between_runs_unless_a_test_seed_is_given():
    from federated_learning.fedlgbm import ClientTrainer, build_fine_grid
    from federated_learning.flower_app import RunSpec

    assert RunSpec("wustl_ehms", "binary").noise_seed is None
    X, y, grid = np.zeros((10, 2)), np.zeros(10), build_fine_grid()
    a, b = (ClientTrainer(X, y, 1).fine_grid_counts(grid, 1.0) for _ in range(2))
    assert not np.array_equal(a, b)
    c, d = (ClientTrainer(X, y, 1, seed=1).fine_grid_counts(grid, 1.0) for _ in range(2))
    np.testing.assert_array_equal(c, d)
