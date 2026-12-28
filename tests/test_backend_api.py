"""
Live HTTP End-to-End Test Suite for Phase 6 Step 2 FastAPI Backend.
Starts a real Uvicorn HTTP server and verifies all 17 requirements via `requests`,
including prediction parity against Step 1 UnifiedModelService, error handling,
CORS headers, psutil monitoring, Swagger docs, and missing-artifact failure behavior.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.model_service import (
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
    SUPPORTED_MODEL_IDS,
    UnifiedModelService,
)
from backend.services.preprocessing_service import (
    INPUT_MODE_PRESCALED,
    INPUT_MODE_RAW,
)
from data_processing.cleaner import DataCleaner
from data_processing.loader import DataLoader


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_uvicorn(project_root: Path, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["IOMT_PROJECT_ROOT"] = str(project_root)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 20.0) -> requests.Response:
    deadline = time.monotonic() + timeout_sec
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise RuntimeError(f"Uvicorn exited early (code={proc.returncode}): {stderr or stdout}")
        try:
            resp = requests.get(f"{base_url}/health", timeout=2.0)
            return resp
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(0.25)
    raise TimeoutError(f"Uvicorn server did not start within {timeout_sec}s: {last_err}")


def _stop_uvicorn(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _load_sample_data():
    test_df = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "test.csv")
    with open(PROJECT_ROOT / "dataset" / "processed" / "feature_names.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)["features"]

    raw_df = DataLoader().load_wustl_raw()
    cleaned_raw, _ = DataCleaner().clean(raw_df)
    y_multi = cleaned_raw["Attack Category"].map({"normal": 0, "Spoofing": 1, "Data Alteration": 2}).astype(int)
    _, raw_test_idx = train_test_split(raw_df.index, test_size=0.20, stratify=y_multi, random_state=42)
    raw_test_df = raw_df.loc[raw_test_idx].reset_index(drop=True)
    return test_df, feature_names, raw_df, raw_test_df


def _to_json_safe_records(df: pd.DataFrame) -> list:
    records = []
    for row in df.to_dict(orient="records"):
        clean_row = {}
        for k, v in row.items():
            if isinstance(v, (np.integer,)):
                clean_row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                clean_row[k] = float(v)
            else:
                clean_row[k] = v
        records.append(clean_row)
    return records


def run_all_http_tests():
    test_df, feature_names, raw_df, raw_test_df = _load_sample_data()
    step1_service = UnifiedModelService()

    # Representative pre-scaled and raw samples (normal, Spoofing, Data Alteration, port alias 'fido')
    prescaled_rows = _to_json_safe_records(test_df[feature_names].iloc[:10])
    fido_rows = raw_df[raw_df["Sport"].astype(str).str.strip() == "fido"].iloc[:1]
    raw_sample_df = pd.concat([raw_test_df.iloc[:4], fido_rows], ignore_index=True)
    raw_rows = _to_json_safe_records(raw_sample_df)

    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = _start_uvicorn(PROJECT_ROOT, port)

    try:
        # 1. Health endpoint + OpenAPI/Swagger availability
        r_health = _wait_for_server(base_url, proc)
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert h["success"] is True
        assert h["status"] == "healthy"
        assert h["models_loaded"] is True
        assert set(h["loaded_models"]) >= set(SUPPORTED_MODEL_IDS)
        assert h["uptime_seconds"] >= 0.0
        print("[PASS] H01: GET /health returned healthy with all 3 cached models")

        r_docs = requests.get(f"{base_url}/docs", timeout=5.0)
        r_openapi = requests.get(f"{base_url}/openapi.json", timeout=5.0)
        assert r_docs.status_code == 200
        assert r_openapi.status_code == 200
        assert "/predict" in r_openapi.json()["paths"]
        print("[PASS] H01b: Swagger /docs and /openapi.json verified")

        # Authenticate as SOC Admin to obtain Bearer JWT for protected endpoints
        r_login = requests.post(
            f"{base_url}/auth/login",
            json={"email": "admin@iomt-soc.local", "password": os.environ.get("IOMT_DEMO_ADMIN_PASSWORD", "Admin@123")},
            timeout=5.0,
        )
        assert r_login.status_code == 200, r_login.text
        http = requests.Session()
        http.headers.update({"Authorization": f"Bearer {r_login.json()['access_token']}"})

        # 2. Model listing
        r_models = http.get(f"{base_url}/models", timeout=5.0)
        assert r_models.status_code == 200, r_models.text
        m = r_models.json()
        assert m["success"] is True
        listed_ids = {item["model_id"] for item in m["models"]}
        assert listed_ids >= set(SUPPORTED_MODEL_IDS)
        for prefix in ("wustl_ehms", "ecu_ioht", "ciciomt2024"):
            assert f"{prefix}__centralized_baseline" in listed_ids
            assert f"{prefix}__multiclass__federated_iid" in listed_ids
        assert set(m["dataset_schemas"].keys()) >= {"wustl_ehms", "ecu_ioht", "ciciomt2024"}
        assert m["feature_count"] == 31
        assert m["feature_names"] == feature_names
        assert m["max_batch_size"] == 500
        assert set(m["supported_input_modes"]) >= {INPUT_MODE_RAW, INPUT_MODE_PRESCALED, "raw_dataset"}
        print("[PASS] H02: GET /models listed WUSTL + prefixed multi-dataset models and schemas")

        # 3. Historical metrics endpoint
        r_metrics = http.get(f"{base_url}/metrics/overview", timeout=5.0)
        assert r_metrics.status_code == 200, r_metrics.text
        met = r_metrics.json()
        assert met["success"] is True
        expected_baseline = json.loads((PROJECT_ROOT / "results/metrics/baseline_evaluation.json").read_text())
        assert met["baseline_evaluation"]["accuracy"] == expected_baseline["accuracy"]
        assert "comparison" in met["federated_evaluation"]
        assert len(met["scientific_disclaimers"]) >= 1
        print("[PASS] H03: GET /metrics/overview returned verified read-only JSON metrics")

        # 3b. Step 1 efficiency benchmark endpoint (requires auth, 200 when authorized)
        assert requests.get(f"{base_url}/metrics/efficiency", timeout=5.0).status_code == 401
        r_eff = http.get(f"{base_url}/metrics/efficiency", timeout=5.0)
        assert r_eff.status_code == 200, r_eff.text
        eff = r_eff.json()
        assert eff["success"] is True
        assert eff["dataset"] == "WUSTL-EHMS-2020"
        assert {item["model"] for item in eff["models"]} == {
            "LightGBM",
            "XGBoost",
            "RandomForest",
            "ExtraTrees",
            "DecisionTree",
        }
        for item in eff["models"]:
            assert item["num_seeds"] == 5
            assert set(item["seeds"]) == {42, 43, 44, 45, 46}
            for key in (
                "model_only_memory_mb",
                "model_load_rss_delta_mb",
                "inference_tracemalloc_peak_mb",
                "peak_rss_mb",
            ):
                assert key in item["metrics"], f"Missing {key} in efficiency response"
        assert len(eff["honesty_observations"]) >= 1
        print("[PASS] H03b: GET /metrics/efficiency returned 5-model x 5-seed benchmark results")

        # 3c. Step 2 multi-dataset evaluation endpoint
        assert requests.get(f"{base_url}/metrics/datasets", timeout=5.0).status_code == 401
        r_ds = http.get(f"{base_url}/metrics/datasets", timeout=5.0)
        assert r_ds.status_code == 200, r_ds.text
        ds_body = r_ds.json()
        assert ds_body["success"] is True
        assert set(ds_body["reports"].keys()) == {"wustl_ehms", "ecu_ioht", "ciciomt2024"}
        print("[PASS] H03c: GET /metrics/datasets returned WUSTL, ECU-IoHT, and CICIoMT2024 results")

        # 3e. Step 3 SecAgg + DP privacy sweep endpoint
        assert requests.get(f"{base_url}/metrics/privacy", timeout=5.0).status_code == 401
        r_priv = http.get(f"{base_url}/metrics/privacy", timeout=5.0)
        assert r_priv.status_code == 200, r_priv.text
        priv_body = r_priv.json()
        assert priv_body["success"] is True
        assert "federated_iid" in priv_body["partitions"]
        assert [r["epsilon_label"] for r in priv_body["partitions"]["federated_iid"]["epsilon_sweep"]] == [
            "1",
            "5",
            "10",
            "inf",
        ]
        print("[PASS] H03e: GET /metrics/privacy returned 5-seed SecAgg+DP epsilon sweep")

        # 3f. Step 4 constrained edge resource profile endpoint
        assert requests.get(f"{base_url}/metrics/edge", timeout=5.0).status_code == 401
        r_edge = http.get(f"{base_url}/metrics/edge", timeout=5.0)
        assert r_edge.status_code == 200, r_edge.text
        edge_body = r_edge.json()
        assert edge_body["success"] is True
        assert len(edge_body["models"]) >= 3
        assert edge_body["execution_environment"]["memory_budget_mb"] == 512.0
        assert all(m["within_512mb_budget"] is True for m in edge_body["models"])
        print("[PASS] H03f: GET /metrics/edge returned 1-core / 512 MB edge profile")

        # 3d. Step 2 per-dataset prediction & feature schema enforcement
        ecu_atk = ds_body["reports"]["ecu_ioht"]["sample_records"]["attack"]
        cic_atk = ds_body["reports"]["ciciomt2024"]["sample_records"]["attack"]
        r_ecu_ok = http.post(
            f"{base_url}/predict",
            json={"model_id": "ecu_ioht__multiclass__federated_iid", "input_mode": "raw_dataset", "features": ecu_atk},
            timeout=5.0,
        )
        assert r_ecu_ok.status_code == 200, r_ecu_ok.text
        assert r_ecu_ok.json()["dataset_id"] == "ecu_ioht"
        assert r_ecu_ok.json()["task_type"] == "multiclass"
        assert isinstance(r_ecu_ok.json()["class_probabilities"], dict)

        r_cic_ok = http.post(
            f"{base_url}/predict",
            json={"model_id": "ciciomt2024__multiclass__centralized_baseline", "input_mode": "raw_dataset", "features": cic_atk},
            timeout=5.0,
        )
        assert r_cic_ok.status_code == 200, r_cic_ok.text
        assert r_cic_ok.json()["dataset_id"] == "ciciomt2024"

        r_cross_bad = http.post(
            f"{base_url}/predict",
            json={"model_id": "ecu_ioht__centralized_baseline", "input_mode": "raw_dataset", "features": prescaled_rows[0]},
            timeout=5.0,
        )
        assert r_cross_bad.status_code == 400, r_cross_bad.text
        print("[PASS] H03d: Per-dataset prefixed /predict and schema rejection verified")

        # 4 & 7 & 17a. Single prediction for each model (prescaled_processed) + Step 1 parity
        for mid in SUPPORTED_MODEL_IDS:
            payload = {
                "model_id": mid,
                "input_mode": INPUT_MODE_PRESCALED,
                "features": prescaled_rows[0],
            }
            r_pred = http.post(f"{base_url}/predict", json=payload, timeout=5.0)
            assert r_pred.status_code == 200, f"{mid}: {r_pred.text}"
            body = r_pred.json()
            ref = step1_service.predict_record(prescaled_rows[0], model_id=mid, input_mode=INPUT_MODE_PRESCALED)
            assert body["success"] is True
            assert body["model_id"] == mid
            assert body["prediction"] == ref["predicted_class"]
            assert body["predicted_label"] == ref["predicted_label"]
            assert body["inference_latency_ms"] >= 0.0
            assert abs(body["attack_probability"] - ref["attack_probability"]) <= 1e-12
        print("[PASS] H04_H07: POST /predict passed for all 3 models (prescaled_processed) with exact parity")

        # 5 & 17b. Batch prediction for each model (prescaled_processed) + Step 1 parity
        for mid in SUPPORTED_MODEL_IDS:
            payload = {
                "model_id": mid,
                "input_mode": INPUT_MODE_PRESCALED,
                "features": prescaled_rows,
            }
            r_batch = http.post(f"{base_url}/predict/batch", json=payload, timeout=5.0)
            assert r_batch.status_code == 200, f"{mid}: {r_batch.text}"
            body = r_batch.json()
            ref = step1_service.predict_batch(prescaled_rows, model_id=mid, input_mode=INPUT_MODE_PRESCALED)
            assert body["success"] is True
            assert body["model_id"] == mid
            assert body["total_records"] == len(prescaled_rows)
            assert body["inference_latency_ms"] >= 0.0
            for idx, item in enumerate(body["predictions"]):
                assert item["prediction"] == ref["predictions"][idx]["predicted_class"]
                assert item["predicted_label"] == ref["predictions"][idx]["predicted_label"]
                assert abs(item["attack_probability"] - ref["predictions"][idx]["attack_probability"]) <= 1e-12
        print("[PASS] H05: POST /predict/batch passed for all 3 models with exact parity")

        # 6 & 17c. Raw WUSTL input (single incl. 'fido' port alias + batch) & Step 1 parity
        for mid in SUPPORTED_MODEL_IDS:
            # Single record with 'fido' alias (index -1)
            raw_fido_rec = raw_rows[-1]
            r_raw_single = http.post(
                f"{base_url}/predict",
                json={"model_id": mid, "input_mode": INPUT_MODE_RAW, "features": raw_fido_rec},
                timeout=5.0,
            )
            assert r_raw_single.status_code == 200, r_raw_single.text
            b_single = r_raw_single.json()
            ref_single = step1_service.predict_record(raw_fido_rec, model_id=mid, input_mode=INPUT_MODE_RAW)
            assert b_single["prediction"] == ref_single["predicted_class"]
            assert abs(b_single["attack_probability"] - ref_single["attack_probability"]) <= 1e-12

            # Batch raw records
            r_raw_batch = http.post(
                f"{base_url}/predict/batch",
                json={"model_id": mid, "input_mode": INPUT_MODE_RAW, "features": raw_rows},
                timeout=5.0,
            )
            assert r_raw_batch.status_code == 200, r_raw_batch.text
            b_batch = r_raw_batch.json()
            ref_batch = step1_service.predict_batch(raw_rows, model_id=mid, input_mode=INPUT_MODE_RAW)
            assert b_batch["total_records"] == len(raw_rows)
            for idx, item in enumerate(b_batch["predictions"]):
                assert item["prediction"] == ref_batch["predictions"][idx]["predicted_class"]
                assert abs(item["attack_probability"] - ref_batch["predictions"][idx]["attack_probability"]) <= 1e-12
        print("[PASS] H06_H17: Raw WUSTL single ('fido') & batch parity verified across all 3 models")

        # 8. Invalid model ID (including Phase 5 experimental rejection)
        for bad_mid in ("unknown_model", "privacy_eps50", ""):
            r_bad = http.post(
                f"{base_url}/predict",
                json={"model_id": bad_mid, "input_mode": INPUT_MODE_PRESCALED, "features": prescaled_rows[0]},
                timeout=5.0,
            )
            assert r_bad.status_code == 422, r_bad.text
            err = r_bad.json()
            assert err["success"] is False and "error" in err and "detail" in err
        print("[PASS] H08: Invalid model identifiers rejected with HTTP 422")

        # 9. Invalid input mode
        r_bad_mode = http.post(
            f"{base_url}/predict",
            json={"model_id": MODEL_CENTRALIZED, "input_mode": "auto_guess", "features": prescaled_rows[0]},
            timeout=5.0,
        )
        assert r_bad_mode.status_code == 422, r_bad_mode.text
        assert r_bad_mode.json()["success"] is False
        print("[PASS] H09: Invalid input_mode rejected with HTTP 422")

        # 10. Missing features
        missing_rec = {k: v for k, v in prescaled_rows[0].items() if k != "Temp"}
        r_miss = http.post(
            f"{base_url}/predict",
            json={"model_id": MODEL_FEDERATED_IID, "input_mode": INPUT_MODE_PRESCALED, "features": missing_rec},
            timeout=5.0,
        )
        assert r_miss.status_code == 400, r_miss.text
        assert r_miss.json()["success"] is False
        assert "Missing required feature" in str(r_miss.json()["detail"])
        print("[PASS] H10: Missing required feature rejected with HTTP 400")

        # 11. Invalid categorical values (Flgs & Sport)
        bad_flgs = dict(raw_rows[0], Flgs="BAD_FLAG")
        r_flgs = http.post(
            f"{base_url}/predict",
            json={"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_RAW, "features": bad_flgs},
            timeout=5.0,
        )
        assert r_flgs.status_code == 400, r_flgs.text
        assert r_flgs.json()["success"] is False

        bad_sport = dict(raw_rows[0], Sport="invalid_port_name")
        r_sport = http.post(
            f"{base_url}/predict",
            json={"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_RAW, "features": bad_sport},
            timeout=5.0,
        )
        assert r_sport.status_code == 400, r_sport.text
        assert r_sport.json()["success"] is False
        print("[PASS] H11: Unknown categorical Flgs and invalid Sport rejected with HTTP 400")

        # 12. NaN and Infinity rejection (non-standard JSON literals and string forms)
        nan_json_str = json.dumps({"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_PRESCALED, "features": dict(prescaled_rows[0], Temp=999999)}).replace("999999", "NaN")
        inf_json_str = json.dumps({"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_PRESCALED, "features": dict(prescaled_rows[0], Temp=999999)}).replace("999999", "Infinity")
        for raw_json_body in (nan_json_str, inf_json_str):
            r_nf = http.post(
                f"{base_url}/predict",
                data=raw_json_body,
                headers={"Content-Type": "application/json"},
                timeout=5.0,
            )
            assert r_nf.status_code == 422, r_nf.text
            assert r_nf.json()["success"] is False

        r_str_nan = http.post(
            f"{base_url}/predict",
            json={"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_PRESCALED, "features": dict(prescaled_rows[0], Temp="NaN")},
            timeout=5.0,
        )
        assert r_str_nan.status_code == 422, r_str_nan.text
        assert r_str_nan.json()["success"] is False
        print("[PASS] H12: NaN and Infinity values rejected with HTTP 422")

        # 13. Batch size > 500 rejection (and boundary 500 accepted)
        oversized_batch = [prescaled_rows[0]] * 501
        r_over = http.post(
            f"{base_url}/predict/batch",
            json={"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_PRESCALED, "features": oversized_batch},
            timeout=5.0,
        )
        assert r_over.status_code == 422, r_over.text
        assert r_over.json()["success"] is False

        max_batch = [prescaled_rows[0]] * 500
        r_max = http.post(
            f"{base_url}/predict/batch",
            json={"model_id": MODEL_FEDERATED_NON_IID, "input_mode": INPUT_MODE_PRESCALED, "features": max_batch},
            timeout=10.0,
        )
        assert r_max.status_code == 200, r_max.text
        assert r_max.json()["total_records"] == 500
        print("[PASS] H13: Batch size 501 rejected (HTTP 422) and boundary 500 succeeded (HTTP 200)")

        # 15. System monitoring endpoint
        r_sys = http.get(f"{base_url}/monitoring/system", timeout=5.0)
        assert r_sys.status_code == 200, r_sys.text
        sys_data = r_sys.json()
        assert sys_data["success"] is True
        assert sys_data["measurement_scope"] == "host_application_machine_only_not_iomt_medical_device"
        assert "not physical iomt medical devices" in sys_data["note"].lower()
        assert sys_data["cpu_usage_percent"] >= 0.0
        assert 0.0 <= sys_data["ram_usage_percent"] <= 100.0
        assert sys_data["ram_used_bytes"] > 0 and sys_data["ram_available_bytes"] > 0
        assert sys_data["backend_uptime_seconds"] >= 0.0
        print("[PASS] H15: GET /monitoring/system returned valid host psutil telemetry")

        # 16. CORS headers (allowed localhost:5173 vs disallowed origin)
        r_cors_preflight = requests.options(
            f"{base_url}/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
            timeout=5.0,
        )
        assert r_cors_preflight.status_code == 200, r_cors_preflight.text
        assert r_cors_preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

        r_cors_get = requests.get(
            f"{base_url}/health",
            headers={"Origin": "http://localhost:5173"},
            timeout=5.0,
        )
        assert r_cors_get.headers.get("access-control-allow-origin") == "http://localhost:5173"

        r_cors_bad = requests.get(
            f"{base_url}/health",
            headers={"Origin": "http://unauthorized.example.com"},
            timeout=5.0,
        )
        assert "access-control-allow-origin" not in {k.lower() for k in r_cors_bad.headers.keys()}
        print("[PASS] H16: CORS headers verified for http://localhost:5173")

    finally:
        _stop_uvicorn(proc)

    # 14. Model loading failure behavior in isolated missing-artifact server
    with tempfile.TemporaryDirectory() as empty_dir:
        fail_port = _get_free_port()
        fail_url = f"http://127.0.0.1:{fail_port}"
        fail_proc = _start_uvicorn(Path(empty_dir), fail_port)
        try:
            r_fail_health = _wait_for_server(fail_url, fail_proc)
            assert r_fail_health.status_code == 503, r_fail_health.text
            fh = r_fail_health.json()
            assert fh["success"] is False
            assert fh["status"] == "unhealthy"
            assert fh["models_loaded"] is False
            assert fh["loaded_models"] == []
            assert fh["model_load_error"]

            r_fail_login = requests.post(
                f"{fail_url}/auth/login",
                json={"email": "admin@iomt-soc.local", "password": os.environ.get("IOMT_DEMO_ADMIN_PASSWORD", "Admin@123")},
                timeout=5.0,
            )
            assert r_fail_login.status_code == 200, r_fail_login.text
            fail_hdrs = {"Authorization": f"Bearer {r_fail_login.json()['access_token']}"}

            r_fail_models = requests.get(f"{fail_url}/models", headers=fail_hdrs, timeout=5.0)
            assert r_fail_models.status_code == 503
            assert r_fail_models.json()["success"] is False

            r_fail_pred = requests.post(
                f"{fail_url}/predict",
                headers=fail_hdrs,
                json={"model_id": MODEL_CENTRALIZED, "input_mode": INPUT_MODE_PRESCALED, "features": prescaled_rows[0]},
                timeout=5.0,
            )
            assert r_fail_pred.status_code == 503
            assert r_fail_pred.json()["success"] is False
            assert r_fail_pred.json()["error"] == "service_unavailable"
            print("[PASS] H14: Missing model artifact startup failure handled gracefully with HTTP 503")
        finally:
            _stop_uvicorn(fail_proc)

    print("\nALL Phase 6 Step 2 live HTTP backend tests passed!")


def test_all_backend_addresses():
    """Lets pytest run this file too (python tasks.py test)."""
    run_all_http_tests()


if __name__ == "__main__":
    run_all_http_tests()
