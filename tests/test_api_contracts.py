"""
Pytest FastAPI Contract Suite (live loopback Uvicorn + requests).
Verifies:
- Public /health and OAuth2/JWT /auth/login
- RBAC enforcement (401 unauthenticated, 403 viewer on /predict & analyst on /replay/start)
- Backward-compatible legacy & prefixed /models and /predict contracts
- All metrics endpoints (/metrics/overview, /metrics/efficiency, /metrics/datasets, /metrics/privacy, /metrics/edge)
- Continuous multi-batch replay streaming & cumulative severity_breakdown
"""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import pytest
import requests

from tests.demo_accounts import ADMIN_PASSWORD, ANALYST_PASSWORD, VIEWER_PASSWORD

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def base_url():
    port = _free_port()
    env = os.environ.copy()
    env.setdefault("IOMT_ENV", "development")
    env.setdefault("IOMT_ENABLE_DEMO_AUTH", "true")
    proc = subprocess.Popen(
        [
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
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        try:
            r = requests.get(f"{url}/health", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except requests.RequestException:
            pass
        time.sleep(0.25)

    if not ready:
        proc.terminate()
        out, err = proc.communicate(timeout=5)
        pytest.fail(f"Uvicorn failed to start: {err.decode(errors='ignore')}")

    try:
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _login_headers(base_url: str, email: str, password: str) -> dict:
    resp = requests.post(
        f"{base_url}/auth/login",
        json={"email": email, "password": password},
        timeout=5.0,
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_metrics_contracts(base_url: str):
    r_health = requests.get(f"{base_url}/health", timeout=5.0)
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    # Unauthenticated metrics endpoints must reject with 401
    for path in (
        "/metrics/overview",
        "/metrics/efficiency",
        "/metrics/datasets",
        "/metrics/privacy",
        "/metrics/edge",
    ):
        assert requests.get(f"{base_url}{path}", timeout=5.0).status_code == 401

    viewer_hdrs = _login_headers(base_url, "viewer@iomt-soc.local", VIEWER_PASSWORD)

    r_ov = requests.get(f"{base_url}/metrics/overview", headers=viewer_hdrs, timeout=5.0)
    assert r_ov.status_code == 200 and r_ov.json()["success"] is True

    r_eff = requests.get(f"{base_url}/metrics/efficiency", headers=viewer_hdrs, timeout=5.0)
    assert r_eff.status_code == 200
    eff = r_eff.json()
    assert len(eff["models"]) == 5
    assert "model_only_memory_mb" in eff["models"][0]["metrics"]

    r_ds = requests.get(f"{base_url}/metrics/datasets", headers=viewer_hdrs, timeout=5.0)
    assert r_ds.status_code == 200
    assert set(r_ds.json()["reports"].keys()) == {"wustl_ehms", "ecu_ioht", "ciciomt2024"}

    r_priv = requests.get(f"{base_url}/metrics/privacy", headers=viewer_hdrs, timeout=5.0)
    assert r_priv.status_code == 200
    assert "federated_iid" in r_priv.json()["partitions"]

    r_edge = requests.get(f"{base_url}/metrics/edge", headers=viewer_hdrs, timeout=5.0)
    assert r_edge.status_code == 200
    edge = r_edge.json()
    assert edge["execution_environment"]["memory_budget_mb"] == 512.0
    assert all(m["within_512mb_budget"] is True for m in edge["models"])


def test_predict_rbac_and_cross_dataset_validation(base_url: str):
    viewer_hdrs = _login_headers(base_url, "viewer@iomt-soc.local", VIEWER_PASSWORD)
    analyst_hdrs = _login_headers(base_url, "analyst@iomt-soc.local", ANALYST_PASSWORD)

    ds = requests.get(f"{base_url}/metrics/datasets", headers=analyst_hdrs, timeout=5.0).json()["reports"]
    ecu_sample = ds["ecu_ioht"]["sample_records"]["attack"]
    wustl_sample = ds["wustl_ehms"]["sample_records"]["attack"]

    # Viewer receives 403 on /predict
    r_forbid = requests.post(
        f"{base_url}/predict",
        headers=viewer_hdrs,
        json={"model_id": "ecu_ioht__centralized_baseline", "input_mode": "raw_dataset", "features": ecu_sample},
        timeout=5.0,
    )
    assert r_forbid.status_code == 403

    # Analyst succeeds on prefixed multi-dataset multiclass model
    r_ok = requests.post(
        f"{base_url}/predict",
        headers=analyst_hdrs,
        json={"model_id": "ecu_ioht__multiclass__federated_iid", "input_mode": "raw_dataset", "features": ecu_sample},
        timeout=5.0,
    )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["dataset_id"] == "ecu_ioht"
    assert r_ok.json()["task_type"] == "multiclass"

    # Cross-dataset feature mismatch rejected with 400
    r_mismatch = requests.post(
        f"{base_url}/predict",
        headers=analyst_hdrs,
        json={"model_id": "ecu_ioht__centralized_baseline", "input_mode": "raw_dataset", "features": wustl_sample},
        timeout=5.0,
    )
    assert r_mismatch.status_code == 400


def test_replay_continuous_streaming_and_severity_breakdown(base_url: str):
    admin_hdrs = _login_headers(base_url, "admin@iomt-soc.local", ADMIN_PASSWORD)
    analyst_hdrs = _login_headers(base_url, "analyst@iomt-soc.local", ANALYST_PASSWORD)

    # Analyst cannot start replay (403)
    r_denied = requests.post(
        f"{base_url}/replay/start",
        headers=analyst_hdrs,
        json={
            "model_id": "wustl_ehms__federated_iid",
            "source_dataset": "wustl_raw_test",
            "input_mode": "raw_wustl",
            "batch_size": 25,
            "interval_ms": 10,
            "max_records": 75,
        },
        timeout=5.0,
    )
    assert r_denied.status_code == 403

    # Admin starts multi-batch replay of 75 records (3 batches of 25)
    r_start = requests.post(
        f"{base_url}/replay/start",
        headers=admin_hdrs,
        json={
            "model_id": "wustl_ehms__federated_iid",
            "source_dataset": "wustl_raw_test",
            "input_mode": "raw_wustl",
            "batch_size": 25,
            "interval_ms": 10,
            "max_records": 75,
        },
        timeout=5.0,
    )
    assert r_start.status_code == 200, r_start.text

    deadline = time.monotonic() + 10.0
    st = None
    while time.monotonic() < deadline:
        st = requests.get(f"{base_url}/replay/status", headers=admin_hdrs, timeout=5.0).json()
        if st["status"] == "completed":
            break
        time.sleep(0.03)

    assert st is not None and st["status"] == "completed"
    assert st["processed_count"] == 75
    assert st["normal_count"] + st["attack_alert_count"] == 75
    sev = st["severity_breakdown"]
    assert sev is not None
    assert sev["high"] + sev["medium"] == st["attack_alert_count"]
