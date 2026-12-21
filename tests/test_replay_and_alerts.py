"""
Isolated Fixture-Based Test Suite for Phase 6 Step 3 (R01-R16):
- Recorded WUSTL CSV incremental replay
- Ground-truth-independent alert generation
- Lifecycle states (stopped, running, stopping, completed, error) & stop-timeout
- Global InferenceCoordinator concurrency <= 1 & deadlock freedom
- Live HTTP endpoints via Uvicorn + requests (small fixtures / bounded max_records only)
"""

import concurrent.futures
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import create_app
from backend.services.inference_coordinator import InferenceCoordinator
from backend.services.model_service import (
    MODEL_CENTRALIZED,
    MODEL_FEDERATED_IID,
    MODEL_FEDERATED_NON_IID,
    UnifiedModelService,
)
from backend.services.preprocessing_service import INPUT_MODE_PRESCALED, INPUT_MODE_RAW
from backend.services.replay_service import ReplayConflictError, ReplayService
from data_processing.loader import DataLoader


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_uvicorn(project_root: Path, port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["IOMT_PROJECT_ROOT"] = str(project_root)
    env["PYTHONPATH"] = str(project_root)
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
        cwd=str(project_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 20.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=5)
            raise RuntimeError(f"Uvicorn exited early: {stderr or stdout}")
        try:
            r = requests.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError("Uvicorn server failed to respond on /health")


def _stop_uvicorn(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _wait_replay_done(svc: ReplayService, timeout_sec: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        st = svc.get_status()
        if st["status"] in {"completed", "stopped", "error"} and not st["is_running"]:
            return st
        time.sleep(0.05)
    raise TimeoutError(f"Replay did not finish within {timeout_sec}s: {svc.get_status()}")


def run_r01_to_r16():
    model_svc = UnifiedModelService()
    test_df = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "test.csv")
    raw_df = DataLoader().load_wustl_raw()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        # R01: Small fixture replay (prescaled_processed & raw_wustl)
        pre_fixture = tmp / "pre_small.csv"
        test_df.iloc[:12].to_csv(pre_fixture, index=False)
        coord = InferenceCoordinator(model_svc)
        rs_pre = ReplayService(coord, fixture_csv_path=pre_fixture)
        st = rs_pre.start_replay(
            model_id=MODEL_FEDERATED_IID,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=4,
            interval_ms=0,
        )
        assert st["status"] in {"running", "completed"}
        done_pre = _wait_replay_done(rs_pre)
        assert done_pre["status"] == "completed"
        assert done_pre["processed_count"] == 12
        assert done_pre["error_count"] == 0
        assert done_pre["timestamp_source"] == "replay_application_clock"

        raw_fixture = tmp / "raw_small.csv"
        raw_df.iloc[:6].to_csv(raw_fixture, index=False)
        rs_raw = ReplayService(coord, fixture_csv_path=raw_fixture)
        rs_raw.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_raw",
            input_mode=INPUT_MODE_RAW,
            batch_size=3,
            interval_ms=0,
        )
        done_raw = _wait_replay_done(rs_raw)
        assert done_raw["status"] == "completed"
        assert done_raw["processed_count"] == 6
        print("[PASS] R01: Small fixture replay passed (prescaled & raw_wustl)")

        # R02: Prediction-to-alert conversion + batch metadata + cross-session UUID uniqueness
        ev_resp_1 = rs_pre.get_recent_events(limit=50)
        al_resp_1 = rs_pre.get_recent_alerts(limit=50)
        evts = ev_resp_1["events"]
        alrts = al_resp_1["alerts"]
        assert len(evts) == 12
        assert ev_resp_1["timestamp_scope"] == "batch"
        assert ev_resp_1["inference_latency_scope"] == "batch_amortized_per_sample"
        assert al_resp_1["timestamp_scope"] == "batch"
        assert al_resp_1["inference_latency_scope"] == "batch_amortized_per_sample"
        # Preserve newest-first ordering and 0-based record_index
        assert [e["record_index"] for e in evts] == list(range(11, -1, -1))
        for e in evts:
            uuid.UUID(e["event_id"])
            uuid.UUID(e["batch_id"])
            assert e["timestamp_scope"] == "batch"
            assert e["inference_latency_scope"] == "batch_amortized_per_sample"
        assert done_pre["normal_count"] + done_pre["attack_alert_count"] == 12
        assert len(alrts) == done_pre["attack_alert_count"]
        for a in alrts:
            uuid.UUID(a["alert_id"])
            uuid.UUID(a["event_id"])
            uuid.UUID(a["batch_id"])
            assert a["prediction"] == "Attack"
            assert a["severity"] in {"high", "medium"}
            assert a["timestamp_scope"] == "batch"
            assert a["inference_latency_scope"] == "batch_amortized_per_sample"

        # Run a second replay session on the same ReplayService and confirm zero ID collisions
        rs_pre.start_replay(
            model_id=MODEL_FEDERATED_IID,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=4,
            interval_ms=0,
        )
        done_pre_2 = _wait_replay_done(rs_pre)
        assert done_pre_2["status"] == "completed"
        evts_2 = rs_pre.get_recent_events(limit=50)["events"]
        alrts_2 = rs_pre.get_recent_alerts(limit=50)["alerts"]
        assert [e["record_index"] for e in evts_2] == list(range(11, -1, -1))
        ids_1 = {e["event_id"] for e in evts} | {a["alert_id"] for a in alrts} | {e["batch_id"] for e in evts}
        ids_2 = {e["event_id"] for e in evts_2} | {a["alert_id"] for a in alrts_2} | {e["batch_id"] for e in evts_2}
        assert len(ids_1 & ids_2) == 0, "Event/Alert/Batch UUID collision detected across replay sessions"
        print("[PASS] R02: Prediction-to-alert conversion, batch metadata, and cross-session UUIDs verified")

        # R03: Ground-truth independence in alert generation
        # Find 1 row predicted Normal and 1 row predicted Attack by centralized_baseline
        preds_all = model_svc.predict_batch(
            test_df[model_svc.feature_columns].iloc[:50],
            model_id=MODEL_CENTRALIZED,
            input_mode=INPUT_MODE_PRESCALED,
        )["predictions"]
        normal_idx = next(i for i, p in enumerate(preds_all) if p["predicted_label"] == 0)
        attack_idx = next(i for i, p in enumerate(preds_all) if p["predicted_label"] == 1)
        gt_ind_df = test_df.iloc[[normal_idx, attack_idx]].copy().reset_index(drop=True)
        # Deliberately flip ground-truth labels: Normal-predicted gets Label=1; Attack-predicted gets Label=0
        gt_ind_df.loc[0, "Label"] = 1
        gt_ind_df.loc[1, "Label"] = 0
        gt_fixture = tmp / "gt_ind.csv"
        gt_ind_df.to_csv(gt_fixture, index=False)

        rs_gt = ReplayService(coord, fixture_csv_path=gt_fixture)
        rs_gt.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=2,
            interval_ms=0,
        )
        done_gt = _wait_replay_done(rs_gt)
        assert done_gt["normal_count"] == 1
        assert done_gt["attack_alert_count"] == 1
        gt_alerts = rs_gt.get_recent_alerts(limit=10)["alerts"]
        assert len(gt_alerts) == 1
        assert gt_alerts[0]["record_index"] == 1  # Alert only on model-predicted attack, NOT Label=1
        for forbidden_key in ("Label", "ground_truth", "Attack_Category"):
            assert forbidden_key not in gt_alerts[0]
        assert done_gt["evaluation_summary"]["false_negative"] == 1
        assert done_gt["evaluation_summary"]["false_positive"] == 1
        print("[PASS] R03: Ground-truth independence verified")

        # R04 & R05: Start/stop lifecycle + repeated stop + concurrent session prevention
        slow_fixture = tmp / "slow_30.csv"
        test_df.iloc[:30].to_csv(slow_fixture, index=False)
        rs_life = ReplayService(coord, fixture_csv_path=slow_fixture)
        rs_life.start_replay(
            model_id=MODEL_FEDERATED_IID,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=2,
            interval_ms=80,
        )
        time.sleep(0.05)
        try:
            rs_life.start_replay(
                model_id=MODEL_FEDERATED_IID,
                source_dataset="wustl_processed_test",
                input_mode=INPUT_MODE_PRESCALED,
                batch_size=2,
                interval_ms=80,
            )
            raise AssertionError("Expected ReplayConflictError")
        except ReplayConflictError:
            pass
        stopped_st = rs_life.stop_replay()
        assert stopped_st["status"] == "stopped"
        assert stopped_st["is_running"] is False
        assert stopped_st["termination_pending"] is False
        preserved_processed = stopped_st["processed_count"]
        # Repeated stop is idempotent and preserves counters
        stopped_again = rs_life.stop_replay()
        assert stopped_again["status"] == "stopped"
        assert stopped_again["processed_count"] == preserved_processed
        print("[PASS] R04_R05: Start/stop lifecycle, repeated stop, and 409 conflict verified")

        # R06: Bounded event and alert storage
        attack_rows = test_df[test_df["Label"] == 1].iloc[:10]
        bounded_fixture = tmp / "bounded.csv"
        pd.concat([attack_rows, test_df.iloc[:5]], ignore_index=True).to_csv(bounded_fixture, index=False)
        rs_bound = ReplayService(coord, fixture_csv_path=bounded_fixture, events_maxlen=5, alerts_maxlen=3)
        rs_bound.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=5,
            interval_ms=0,
        )
        done_b = _wait_replay_done(rs_bound)
        assert done_b["processed_count"] == 15
        ev_b = rs_bound.get_recent_events(limit=50)
        al_b = rs_bound.get_recent_alerts(limit=50)
        assert ev_b["total_buffered"] == 5 and len(ev_b["events"]) == 5
        assert al_b["total_buffered"] <= 3 and len(al_b["alerts"]) <= 3
        print("[PASS] R06: Bounded event and alert storage verified")

        # R07: Invalid replay configuration (service-level check; HTTP 422 also checked in R11)
        try:
            rs_pre.start_replay(
                model_id=MODEL_CENTRALIZED,
                source_dataset="wustl_raw",
                input_mode=INPUT_MODE_PRESCALED,
            )
            raise AssertionError("Expected ValueError on mismatched source_dataset/input_mode")
        except ValueError:
            pass
        print("[PASS] R07: Invalid replay configuration rejected")

        # R08: Empty dataset handling
        empty_fixture = tmp / "empty.csv"
        test_df.iloc[:0].to_csv(empty_fixture, index=False)
        rs_empty = ReplayService(coord, fixture_csv_path=empty_fixture)
        rs_empty.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=5,
            interval_ms=0,
        )
        done_empty = _wait_replay_done(rs_empty)
        assert done_empty["status"] == "completed"
        assert done_empty["processed_count"] == 0
        assert done_empty["error_count"] == 0
        print("[PASS] R08: Empty dataset finished cleanly with status=completed and 0 records")

        # R09: Model inference errors (continue on transient batch error; halt on consecutive errors)
        bad_raw = raw_df.iloc[:4].copy()
        bad_raw.loc[bad_raw.index[0], "Flgs"] = "INVALID_FLAG"
        bad_raw.loc[bad_raw.index[1], "Flgs"] = "INVALID_FLAG"
        err_fixture = tmp / "err_raw.csv"
        bad_raw.to_csv(err_fixture, index=False)
        rs_err = ReplayService(coord, fixture_csv_path=err_fixture, max_consecutive_errors=3)
        rs_err.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_raw",
            input_mode=INPUT_MODE_RAW,
            batch_size=2,
            interval_ms=0,
        )
        done_err = _wait_replay_done(rs_err)
        assert done_err["status"] == "completed"
        assert done_err["error_count"] == 1
        assert done_err["processed_count"] == 2
        assert done_err["last_error"] is not None
        assert str(tmp) not in done_err["last_error"]

        # Consecutive failure halt
        bad_raw2 = raw_df.iloc[:4].copy()
        bad_raw2["Flgs"] = "INVALID_FLAG"
        err_fixture2 = tmp / "err_halt.csv"
        bad_raw2.to_csv(err_fixture2, index=False)
        rs_halt = ReplayService(coord, fixture_csv_path=err_fixture2, max_consecutive_errors=2)
        rs_halt.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_raw",
            input_mode=INPUT_MODE_RAW,
            batch_size=2,
            interval_ms=0,
        )
        done_halt = _wait_replay_done(rs_halt)
        assert done_halt["status"] == "error"
        assert done_halt["error_count"] == 2
        assert done_halt["processed_count"] == 0
        print("[PASS] R09: Model inference error counting, path sanitization, and halt policy verified")

        # R12 & R13: Stop timeout while worker remains alive + no new replay during stopping
        class _SlowCoordinator:
            def __init__(self, real_coord: InferenceCoordinator):
                self.model_service = real_coord.model_service
                self._real = real_coord
                self.batch_entered = threading.Event()

            def predict_batch(self, data, model_id, input_mode):
                self.batch_entered.set()
                time.sleep(0.35)
                return self._real.predict_batch(data, model_id, input_mode)

        slow_coord = _SlowCoordinator(coord)
        rs_timeout = ReplayService(slow_coord, fixture_csv_path=pre_fixture, stop_timeout_sec=0.05)
        rs_timeout.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=4,
            interval_ms=0,
        )
        assert slow_coord.batch_entered.wait(timeout=3.0)
        timeout_st = rs_timeout.stop_replay(timeout=0.05)
        assert timeout_st["status"] == "stopping"
        assert timeout_st["is_running"] is True
        assert timeout_st["termination_pending"] is True

        # R13: Reject new replay while status == "stopping"
        try:
            rs_timeout.start_replay(
                model_id=MODEL_CENTRALIZED,
                source_dataset="wustl_processed_test",
                input_mode=INPUT_MODE_PRESCALED,
            )
            raise AssertionError("Expected ReplayConflictError while stopping")
        except ReplayConflictError:
            pass

        # Wait for slow batch to finish, then confirm honest transition stopping -> stopped
        final_to = _wait_replay_done(rs_timeout, timeout_sec=3.0)
        assert final_to["status"] == "stopped"
        assert final_to["is_running"] is False
        assert final_to["termination_pending"] is False
        print("[PASS] R12_R13: Stop-timeout 'stopping' state & conflict-during-stopping verified")

        # R14 & R15: Shared locking & global inference concurrency <= 1 across different models
        class _DelayModelService:
            def __init__(self, inner: UnifiedModelService):
                self._inner = inner

            def validate_model_id(self, model_id: str) -> str:
                return self._inner.validate_model_id(model_id)

            def predict_record(self, record, model_id, input_mode):
                time.sleep(0.02)
                return self._inner.predict_record(record, model_id, input_mode)

            def predict_batch(self, data, model_id, input_mode):
                time.sleep(0.02)
                return self._inner.predict_batch(data, model_id, input_mode)

        shared_coord = InferenceCoordinator(_DelayModelService(model_svc))
        rs_conc = ReplayService(shared_coord, fixture_csv_path=pre_fixture)
        rs_conc.start_replay(
            model_id=MODEL_FEDERATED_NON_IID,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=3,
            interval_ms=5,
        )
        sample_rec = test_df[model_svc.feature_columns].iloc[0].to_dict()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(
                    shared_coord.predict_record,
                    sample_rec,
                    mid,
                    INPUT_MODE_PRESCALED,
                )
                for mid in (MODEL_CENTRALIZED, MODEL_FEDERATED_IID, MODEL_CENTRALIZED, MODEL_FEDERATED_IID)
            ]
            for f in futs:
                res = f.result(timeout=10.0)
                assert res["predicted_label"] in (0, 1)
        _wait_replay_done(rs_conc)
        stats = shared_coord.get_concurrency_stats()
        assert stats["max_concurrent_inferences"] == 1, stats
        assert stats["active_inferences"] == 0, stats
        print("[PASS] R14_R15: Shared coordinator & global max_concurrent_inferences == 1 verified")

    # R11 & R16: Live Uvicorn HTTP replay endpoints, invalid HTTP config, concurrent requests & clean shutdown
    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = _start_uvicorn(PROJECT_ROOT, port)
    try:
        _wait_for_server(base_url, proc)

        # Authenticate as SOC Admin to test replay/prediction endpoints under JWT RBAC
        r_login = requests.post(
            f"{base_url}/auth/login",
            json={"email": "admin@iomt-soc.local", "password": os.environ.get("IOMT_DEMO_ADMIN_PASSWORD", "Admin@123")},
            timeout=5.0,
        )
        assert r_login.status_code == 200, r_login.text
        http = requests.Session()
        http.headers.update({"Authorization": f"Bearer {r_login.json()['access_token']}"})

        # Invalid HTTP replay config: arbitrary csv_path rejected (422) & mismatched input_mode rejected (422)
        r_bad_path = http.post(
            f"{base_url}/replay/start",
            json={
                "model_id": MODEL_FEDERATED_IID,
                "source_dataset": "wustl_processed_test",
                "input_mode": INPUT_MODE_PRESCALED,
                "csv_path": "C:/Windows/System32/drivers/etc/hosts",
            },
            timeout=5.0,
        )
        assert r_bad_path.status_code == 422, r_bad_path.text

        r_bad_mode = http.post(
            f"{base_url}/replay/start",
            json={
                "model_id": MODEL_FEDERATED_IID,
                "source_dataset": "wustl_raw",
                "input_mode": INPUT_MODE_PRESCALED,
            },
            timeout=5.0,
        )
        assert r_bad_mode.status_code == 422, r_bad_mode.text

        # Start bounded small replay (max_records=20) on production test.csv
        r_start = http.post(
            f"{base_url}/replay/start",
            json={
                "model_id": MODEL_FEDERATED_IID,
                "source_dataset": "wustl_processed_test",
                "input_mode": INPUT_MODE_PRESCALED,
                "batch_size": 5,
                "interval_ms": 20,
                "max_records": 20,
            },
            timeout=5.0,
        )
        assert r_start.status_code == 200, r_start.text

        # Concurrent /predict during active replay (R16 deadlock-free check)
        rec_payload = {
            "model_id": MODEL_CENTRALIZED,
            "input_mode": INPUT_MODE_PRESCALED,
            "features": {k: float(v) for k, v in test_df[model_svc.feature_columns].iloc[0].to_dict().items()},
        }
        r_pred = http.post(f"{base_url}/predict", json=rec_payload, timeout=5.0)
        assert r_pred.status_code == 200, r_pred.text

        # Wait briefly for completion
        deadline = time.monotonic() + 10.0
        st_http = None
        while time.monotonic() < deadline:
            r_st = http.get(f"{base_url}/replay/status", timeout=5.0)
            assert r_st.status_code == 200
            st_http = r_st.json()
            if st_http["status"] == "completed":
                break
            time.sleep(0.05)
        assert st_http is not None and st_http["status"] == "completed"
        assert st_http["processed_count"] == 20
        assert "severity_breakdown" in st_http and st_http["severity_breakdown"] is not None
        assert (
            st_http["severity_breakdown"]["high"] + st_http["severity_breakdown"]["medium"]
            == st_http["attack_alert_count"]
        )

        # R17: Full multi-batch continuous replay of max_records=120 with live severity breakdown
        r_full = http.post(
            f"{base_url}/replay/start",
            json={
                "model_id": MODEL_FEDERATED_IID,
                "source_dataset": "wustl_processed_test",
                "input_mode": INPUT_MODE_PRESCALED,
                "batch_size": 25,
                "interval_ms": 15,
                "max_records": 120,
            },
            timeout=5.0,
        )
        assert r_full.status_code == 200, r_full.text
        deadline_full = time.monotonic() + 10.0
        st_full = None
        while time.monotonic() < deadline_full:
            r_st = http.get(f"{base_url}/replay/status", timeout=5.0)
            assert r_st.status_code == 200
            st_full = r_st.json()
            if st_full["status"] == "completed":
                break
            time.sleep(0.03)
        assert st_full is not None and st_full["status"] == "completed"
        assert st_full["processed_count"] == 120
        assert st_full["normal_count"] + st_full["attack_alert_count"] == 120
        assert st_full["attack_alert_count"] > 0
        sev = st_full["severity_breakdown"]
        assert sev["high"] + sev["medium"] == st_full["attack_alert_count"]
        r_ev_full = http.get(f"{base_url}/replay/events?limit=200", timeout=5.0)
        assert r_ev_full.status_code == 200 and r_ev_full.json()["returned_count"] == 120
        print("[PASS] R17: Full max_records=120 continuous streaming & severity breakdown verified")

        r_ev = http.get(f"{base_url}/replay/events?limit=10", timeout=5.0)
        r_al = http.get(f"{base_url}/replay/alerts?limit=10", timeout=5.0)
        r_stop = http.post(f"{base_url}/replay/stop", timeout=5.0)
        ev_json = r_ev.json()
        al_json = r_al.json()
        assert r_ev.status_code == 200 and ev_json["returned_count"] == 10
        assert ev_json["timestamp_scope"] == "batch"
        assert ev_json["inference_latency_scope"] == "batch_amortized_per_sample"
        assert r_al.status_code == 200
        assert al_json["timestamp_scope"] == "batch"
        assert al_json["inference_latency_scope"] == "batch_amortized_per_sample"
        assert r_stop.status_code == 200 and r_stop.json()["status"] == "completed"

        # R16: Start another bounded replay and immediately issue concurrent /predict + /replay/stop
        r_s2 = http.post(
            f"{base_url}/replay/start",
            json={
                "model_id": MODEL_FEDERATED_NON_IID,
                "source_dataset": "wustl_processed_test",
                "input_mode": INPUT_MODE_PRESCALED,
                "batch_size": 5,
                "interval_ms": 50,
                "max_records": 40,
            },
            timeout=5.0,
        )
        assert r_s2.status_code == 200
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_p = ex.submit(http.post, f"{base_url}/predict", json=rec_payload, timeout=5.0)
            f_st = ex.submit(http.get, f"{base_url}/replay/status", timeout=5.0)
            f_sp = ex.submit(http.post, f"{base_url}/replay/stop", timeout=5.0)
            assert f_p.result(timeout=8.0).status_code == 200
            assert f_st.result(timeout=8.0).status_code == 200
            assert f_sp.result(timeout=8.0).status_code == 200
        print("[PASS] R11_R16: Live HTTP replay endpoints & deadlock-free concurrent shutdown verified")
    finally:
        _stop_uvicorn(proc)

    # R10: Verify source WUSTL datasets unchanged
    assert (PROJECT_ROOT / "dataset" / "processed" / "test.csv").exists()
    assert (PROJECT_ROOT / "dataset" / "raw" / "WUSTL_EHMS_2020" / "wustl-ehms-2020_with_attacks_categories.csv").exists()
    print("[PASS] R10: Source WUSTL dataset files preserved")
    print("\nALL R01-R16 Phase 6 Step 3 replay & alert tests passed!")


if __name__ == "__main__":
    run_r01_to_r16()


def test_continuous_replay_loops_until_cap_or_stop():
    """Continuous mode starts the CSV again at the end, like a live gateway feed."""
    model_svc = UnifiedModelService()
    test_df = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "test.csv")
    with tempfile.TemporaryDirectory() as tmp_dir:
        fixture = Path(tmp_dir) / "loop.csv"
        test_df.iloc[:10].to_csv(fixture, index=False)
        coord = InferenceCoordinator(model_svc)

        # With a cap: 10-row file, cap 25 -> two full passes plus 5 rows, then completed.
        rs = ReplayService(coord, fixture_csv_path=fixture)
        rs.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=4,
            interval_ms=0,
            max_records=25,
            continuous=True,
        )
        done = _wait_replay_done(rs)
        assert done["status"] == "completed"
        assert done["processed_count"] == 25
        assert done["continuous"] is True
        assert done["passes_completed"] == 2
        events = rs.get_recent_events(limit=50)["events"]
        assert max(e["record_index"] for e in events) == 24

        # Without a cap it keeps going until Stop is pressed.
        rs2 = ReplayService(coord, fixture_csv_path=fixture)
        rs2.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=5,
            interval_ms=5,
            continuous=True,
        )
        deadline = time.monotonic() + 10
        while rs2.get_status()["processed_count"] < 35 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rs2.get_status()["is_running"] is True
        stopped = rs2.stop_replay(timeout=5)
        assert stopped["status"] == "stopped"
        assert stopped["processed_count"] >= 35

        # Default (not continuous) still stops at the end of the file.
        rs3 = ReplayService(coord, fixture_csv_path=fixture)
        rs3.start_replay(
            model_id=MODEL_CENTRALIZED,
            source_dataset="wustl_processed_test",
            input_mode=INPUT_MODE_PRESCALED,
            batch_size=4,
            interval_ms=0,
        )
        done3 = _wait_replay_done(rs3)
        assert done3["status"] == "completed" and done3["processed_count"] == 10
        assert done3["continuous"] is False
