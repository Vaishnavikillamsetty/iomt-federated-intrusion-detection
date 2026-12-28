"""Tests for the parts of the website that show all three datasets."""

import json
import time
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from backend.schemas.replay import ReplayStartRequest
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.metrics_service import MetricsService
from backend.services.model_service import UnifiedModelService
from backend.services.replay_service import ReplayService

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS = ("wustl_ehms", "ecu_ioht", "ciciomt2024")


@pytest.fixture(scope="module")
def replay():
    coordinator = InferenceCoordinator(UnifiedModelService(PROJECT_ROOT))
    return ReplayService(coordinator=coordinator, project_root=PROJECT_ROOT)


def play(replay, model_id, source, max_records):
    replay.start_replay(
        model_id=model_id, source_dataset=source, input_mode="raw_dataset",
        batch_size=20, interval_ms=0, max_records=max_records,
    )
    for _ in range(300):
        status = replay.get_status()
        if status["status"] in ("completed", "error"):
            return status
        time.sleep(0.1)
    raise AssertionError("The replay did not end.")


def test_replay_of_all_datasets_uses_the_model_of_each_dataset(replay):
    status = play(replay, "all_datasets__fedlgbm_secagg_dp", "all_datasets_test", 180)
    assert status["status"] == "completed"
    assert status["error_count"] == 0
    assert {name: c["processed_count"] for name, c in status["per_dataset"].items()} == dict.fromkeys(DATASETS, 60)
    for key in ("processed_count", "normal_count", "attack_alert_count"):
        assert sum(c[key] for c in status["per_dataset"].values()) == status[key]


@pytest.mark.parametrize("dataset", ("ecu_ioht", "ciciomt2024"))
def test_replay_of_one_dataset(replay, dataset):
    status = play(replay, f"{dataset}__fedlgbm_secagg", f"{dataset}_raw_test", 40)
    assert status["status"] == "completed"
    assert list(status["per_dataset"]) == [dataset]
    assert status["per_dataset"][dataset]["evaluated_records"] == 40


@pytest.mark.parametrize("model_id, source", [
    ("ecu_ioht__fedlgbm_secagg_dp", "ciciomt2024_raw_test"),
    ("ecu_ioht__fedlgbm_secagg_dp", "all_datasets_test"),
    ("all_datasets__fedlgbm_secagg_dp", "ecu_ioht_raw_test"),
])
def test_a_model_never_gets_the_records_of_another_dataset(model_id, source):
    with pytest.raises(ValidationError):
        ReplayStartRequest(model_id=model_id, source_dataset=source, input_mode="raw_dataset")


@pytest.mark.parametrize("dataset, features, records", [("ecu_ioht", 14, 19458), ("ciciomt2024", 45, 5000)])
def test_recorded_test_files_have_normal_and_attack_records(dataset, features, records):
    table = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / f"{dataset}_raw_test.csv")
    assert len(table) == records
    assert len(table.columns) >= features + 1


def test_dashboard_has_the_same_fields_for_every_dataset():
    dashboard = MetricsService(PROJECT_ROOT).get_dashboard()
    datasets = dashboard["datasets"]
    assert [d["dataset_id"] for d in datasets] == list(DATASETS)
    assert len({tuple(sorted(d)) for d in datasets}) == 1

    # The numbers must be the ones that the training wrote.
    wustl = datasets[0]["detector"]
    matrix = wustl["confusion_matrix"]
    recall = matrix["true_positive"] / (matrix["true_positive"] + matrix["false_negative"])
    assert wustl["recall"] == pytest.approx(recall, abs=1e-4)
    json.dumps(dashboard, allow_nan=False)
