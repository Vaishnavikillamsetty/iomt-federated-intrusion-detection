"""
Focused Security Hardening Tests (Task 4):
Verifies path redaction, relative artifact exposure, Pydantic input DoS bounds,
HTTP body size limit (413), security response headers, CORS header narrowing,
error code normalization, and IOMT_DISABLE_DOCS toggle.
"""

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.demo_accounts import ADMIN_PASSWORD
from pydantic import ValidationError
from backend.schemas.prediction import (
    MAX_FEATURE_KEYS,
    MAX_STRING_VALUE_LEN,
    SinglePredictionRequest,
)
from backend.services.security_utils import (
    sanitize_error_message,
    to_relative_artifact_path,
)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_uvicorn(project_root: Path, port: int, extra_env=None) -> subprocess.Popen:
    env = os.environ.copy()
    env["IOMT_PROJECT_ROOT"] = str(project_root)
    env["PYTHONPATH"] = str(project_root)
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen(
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
        text=True,
    )


def _wait_ready(base_url: str, proc: subprocess.Popen) -> requests.Response:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Uvicorn exited early: {err or out}")
        try:
            r = requests.get(f"{base_url}/health", timeout=2.0)
            if r.status_code in (200, 503):
                return r
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError("Uvicorn server timed out waiting for /health")


def _stop_uvicorn(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_path_redaction_and_relative_artifacts():
    root = Path(r"C:\Users\alice\My Project Root")
    exc = FileNotFoundError(
        r"Missing C:\Users\alice\My Project Root\dataset\raw.csv and \\filesrv\share\secret.csv and /app/private/key.pem"
    )
    sanitized = sanitize_error_message(exc, [root])
    assert "alice" not in sanitized
    assert "filesrv" not in sanitized
    assert "/app/private" not in sanitized
    assert sanitized.count("<redacted_path>") >= 3

    rel = to_relative_artifact_path(
        str(PROJECT_ROOT / "models" / "fedlgbm" / "wustl_ehms" / "preprocessor.joblib"),
        PROJECT_ROOT,
    )
    assert rel == "models/fedlgbm/wustl_ehms/preprocessor.joblib"
    ext = to_relative_artifact_path(r"D:\somewhere\secret\model.bin", PROJECT_ROOT)
    assert ext == "<external>/model.bin"
    print("[PASS] S01: Shared path redaction and relative artifact paths verified")


def test_schema_dos_bounds():
    too_many_keys = {f"f_{i}": 1.0 for i in range(MAX_FEATURE_KEYS + 1)}
    try:
        SinglePredictionRequest(
            model_id="wustl_ehms__centralized_baseline",
            input_mode="raw_wustl",
            features=too_many_keys,
        )
        raise AssertionError("Expected ValidationError for >64 feature keys")
    except ValidationError:
        pass

    long_val = "A" * (MAX_STRING_VALUE_LEN + 1)
    try:
        SinglePredictionRequest(
            model_id="wustl_ehms__centralized_baseline",
            input_mode="raw_wustl",
            features={"Flgs": long_val},
        )
        raise AssertionError("Expected ValidationError for oversized string value")
    except ValidationError:
        pass
    print("[PASS] S02: Schema feature-key and string-length DoS bounds verified")


def test_http_hardening_and_startup_redaction():
    # 1. Normal server security checks
    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = _start_uvicorn(
        PROJECT_ROOT,
        port,
        extra_env={"IOMT_CORS_ORIGINS": "http://127.0.0.1:5173, *"},
    )
    try:
        r_health = _wait_ready(base_url, proc)
        assert r_health.status_code == 200
        assert r_health.headers.get("x-content-type-options") == "nosniff"
        assert r_health.headers.get("x-frame-options") == "DENY"
        assert r_health.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert r_health.headers.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
        assert r_health.headers.get("cache-control") == "no-store"

        # Authenticate as demo admin before checking protected GET /models
        r_login = requests.post(
            f"{base_url}/auth/login",
            json={"email": "admin@iomt-soc.local", "password": ADMIN_PASSWORD},
            timeout=5.0,
        )
        assert r_login.status_code == 200, r_login.text
        auth_headers = {"Authorization": f"Bearer {r_login.json()['access_token']}"}

        # GET /models exposes relative paths only (no host filesystem prefix)
        r_models = requests.get(f"{base_url}/models", headers=auth_headers, timeout=5.0)
        assert r_models.status_code == 200
        for item in r_models.json()["models"]:
            for p in item["artifact_paths"]:
                assert not Path(p).is_absolute(), f"Absolute path leaked: {p}"
                assert p.startswith("models/"), f"Unexpected path format: {p}"

        # CORS rejects wildcard '*' and arbitrary disallowed header
        r_cors_bad = requests.get(f"{base_url}/health", headers={"Origin": "https://evil.example"}, timeout=5.0)
        assert "access-control-allow-origin" not in {k.lower() for k in r_cors_bad.headers}
        r_preflight = requests.options(
            f"{base_url}/predict",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Custom-Unsafe",
            },
            timeout=5.0,
        )
        assert r_preflight.status_code in (200, 400)
        allow_hdrs = r_preflight.headers.get("access-control-allow-headers", "")
        assert "*" not in allow_hdrs and "x-custom-unsafe" not in allow_hdrs.lower()

        # 404 & 405 error normalization
        r_404 = requests.get(f"{base_url}/nonexistent-route", timeout=5.0)
        assert r_404.status_code == 404
        assert r_404.json()["error"] == "not_found"
        r_405 = requests.delete(f"{base_url}/health", timeout=5.0)
        assert r_405.status_code == 405
        assert r_405.json()["error"] == "method_not_allowed"

        # Oversized payload (> 2 MiB) -> 413 payload_too_large (both Content-Length and streamed chunks)
        huge_body = b'{"model_id":"wustl_ehms__centralized_baseline","input_mode":"raw_wustl","features":{"Temp":"' + (b"x" * (2 * 1024 * 1024 + 128)) + b'"}}'
        r_413 = requests.post(
            f"{base_url}/predict",
            data=huge_body,
            headers={"Content-Type": "application/json", "Origin": "http://127.0.0.1:5173"},
            timeout=5.0,
        )
        assert r_413.status_code == 413, r_413.text
        assert r_413.json()["error"] == "payload_too_large"
        assert r_413.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

        def _chunked_huge():
            yield b'{"features":{"Temp":"'
            for _ in range(34):
                yield b"a" * 65536
            yield b'"}}'

        r_413_chunked = requests.post(
            f"{base_url}/predict",
            data=_chunked_huge(),
            headers={"Content-Type": "application/json"},
            timeout=5.0,
        )
        assert r_413_chunked.status_code == 413, r_413_chunked.text
        assert r_413_chunked.json()["error"] == "payload_too_large"
        print("[PASS] S03: Security headers, relative /models paths, CORS, 404/405, and 413 caps verified")
    finally:
        _stop_uvicorn(proc)

    # 2. Startup error path redaction & IOMT_DISABLE_DOCS=1 check
    with tempfile.TemporaryDirectory() as empty_dir:
        port2 = _get_free_port()
        url2 = f"http://127.0.0.1:{port2}"
        proc2 = _start_uvicorn(Path(empty_dir), port2, extra_env={"IOMT_DISABLE_DOCS": "1"})
        try:
            r_503 = _wait_ready(url2, proc2)
            assert r_503.status_code == 503
            err_msg = r_503.json()["model_load_error"]
            assert "<redacted_path>" in err_msg
            assert empty_dir not in err_msg

            assert requests.get(f"{url2}/docs", timeout=5.0).status_code == 404
            assert requests.get(f"{url2}/openapi.json", timeout=5.0).status_code == 404
            print("[PASS] S04: Redacted 503 startup errors and IOMT_DISABLE_DOCS=1 verified")
        finally:
            _stop_uvicorn(proc2)


if __name__ == "__main__":
    test_path_redaction_and_relative_artifacts()
    test_schema_dos_bounds()
    test_http_hardening_and_startup_redaction()
    print("\nALL Security Hardening tests passed!")
