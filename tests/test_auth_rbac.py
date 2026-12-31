"""
Focused OAuth2 Password JWT Authentication and Role-Based Access Control (RBAC) Tests:
- Valid login via OAuth2 form (/auth/token) and JSON (/auth/login) for admin, analyst, viewer
- /auth/me verification (no password/hash/secret leaks)
- Email-as-username semantics, invalid credentials, Basic/missing/invalid/expired JWT -> 401
- Complete endpoint x role permission matrix across all FastAPI routes (401/403 enforcement)
- OpenAPI OAuth2PasswordBearer security scheme (tokenUrl=/auth/token) and route security metadata
- Safe production failure when auth configuration is incomplete & disabling default demo accounts
"""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import jwt
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.demo_accounts import ADMIN_PASSWORD, ANALYST_PASSWORD, VIEWER_PASSWORD
from backend.services.auth import AuthConfigurationError, AuthService


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_uvicorn(port: int, extra_env=None) -> subprocess.Popen:
    env = os.environ.copy()
    env["IOMT_PROJECT_ROOT"] = str(PROJECT_ROOT)
    env["PYTHONPATH"] = str(PROJECT_ROOT)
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


def _wait_ready(base_url: str, proc: subprocess.Popen, codes=(200,)) -> requests.Response:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Uvicorn exited early: {err or out}")
        try:
            r = requests.get(f"{base_url}/health", timeout=2.0)
            if r.status_code in codes:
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


def test_auth_service_unit_guards():
    # Direct AuthService without enable_demo_auth or IOMT_USERS_JSON must not auto-activate defaults
    saved_env = os.environ.get("IOMT_ENV")
    saved_demo = os.environ.get("IOMT_ENABLE_DEMO_AUTH")
    saved_users = os.environ.get("IOMT_USERS_JSON")
    try:
        for k in ("IOMT_ENV", "IOMT_ENABLE_DEMO_AUTH", "IOMT_USERS_JSON"):
            os.environ.pop(k, None)
        try:
            AuthService(environment="development")
            raise AssertionError("Expected AuthConfigurationError without explicit demo/users opt-in")
        except AuthConfigurationError:
            pass

        # Production mode rejects missing secret, short secret, and demo opt-in
        for bad_kwargs in (
            {"environment": "production", "enable_demo_auth": True, "jwt_secret": "x" * 40},
            {"environment": "production", "enable_demo_auth": False, "jwt_secret": "short"},
            {"environment": "production", "enable_demo_auth": False, "jwt_secret": "x" * 40, "users_json": ""},
        ):
            try:
                AuthService(**bad_kwargs)
                raise AssertionError(f"Expected AuthConfigurationError for {bad_kwargs}")
            except AuthConfigurationError:
                pass
    finally:
        if saved_env is not None:
            os.environ["IOMT_ENV"] = saved_env
        if saved_demo is not None:
            os.environ["IOMT_ENABLE_DEMO_AUTH"] = saved_demo
        if saved_users is not None:
            os.environ["IOMT_USERS_JSON"] = saved_users

    # Expired token & forged alg rejection
    svc = AuthService(
        environment="development",
        enable_demo_auth=True,
        jwt_secret="dev-test-signing-key-32-chars-minimum",
        token_ttl_seconds=60,
    )
    expired_tok = jwt.encode(
        {"sub": "admin", "role": "admin", "iat": 1000, "exp": 1001},
        "dev-test-signing-key-32-chars-minimum",
        algorithm="HS256",
    )
    for bad_tok in (expired_tok, "not.a.jwt", "eyJhbGciOiJub25lIn0.eyJzdWIiOiJhZG1pbiIsInJvbGUiOiJhZG1pbiJ9."):
        try:
            svc.decode_access_token(bad_tok)
            raise AssertionError("Expected HTTPException 401")
        except Exception as exc:
            assert getattr(exc, "status_code", None) == 401
    print("[PASS] A01: AuthService config guards, explicit HS256 check, and expired/forged rejection verified")


def test_http_jwt_and_rbac_matrix():
    df_test = pd.read_csv(PROJECT_ROOT / "dataset" / "processed" / "wustl_raw_test.csv", nrows=2)
    sample_records = json.loads((PROJECT_ROOT / "dataset" / "processed" / "sample_records.json").read_text())
    feat_cols = list(sample_records["wustl_ehms"]["normal"])
    sample_row = json.loads(df_test[feat_cols].iloc[0].to_json())
    sample_batch = json.loads(df_test[feat_cols].to_json(orient="records"))

    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    dev_secret = "unit-test-jwt-secret-with-32plus-bytes"
    proc = _start_uvicorn(
        port,
        extra_env={
            "IOMT_ENV": "development",
            "IOMT_ENABLE_DEMO_AUTH": "true",
            "IOMT_JWT_SECRET": dev_secret,
        },
    )
    try:
        r_health = _wait_ready(base_url, proc)
        assert r_health.status_code == 200
        assert requests.get(f"{base_url}/auth/mode", timeout=5.0).json()["demo_auth_enabled"] is True

        # Verify OpenAPI OAuth2PasswordBearer security scheme (Swagger email/password form) & route security tags
        openapi = requests.get(f"{base_url}/openapi.json", timeout=5.0).json()
        schemes = openapi.get("components", {}).get("securitySchemes", {})
        assert "HTTPBearer" not in schemes, f"Legacy HTTPBearer still present: {schemes}"
        assert "OAuth2PasswordBearer" in schemes
        oauth2_schema = schemes["OAuth2PasswordBearer"]
        assert oauth2_schema["type"] == "oauth2"
        assert oauth2_schema["flows"]["password"]["tokenUrl"] == "/auth/token"

        assert "security" not in openapi["paths"]["/health"]["get"]
        assert "security" not in openapi["paths"]["/auth/mode"]["get"]
        assert "security" not in openapi["paths"]["/auth/login"]["post"]
        assert "security" not in openapi["paths"]["/auth/token"]["post"]
        for protected_path, meth in (
            ("/auth/me", "get"),
            ("/models", "get"),
            ("/metrics/dashboard", "get"),
            ("/predict/samples", "get"),
            ("/monitoring/system", "get"),
            ("/predict", "post"),
            ("/predict/batch", "post"),
            ("/replay/status", "get"),
            ("/replay/start", "post"),
            ("/replay/stop", "post"),
            ("/replay/events", "get"),
            ("/replay/alerts", "get"),
        ):
            route_sec = openapi["paths"][protected_path][meth].get("security")
            assert route_sec == [{"OAuth2PasswordBearer": []}], (
                f"Expected OAuth2PasswordBearer security on {protected_path}, got {route_sec}"
            )

        # Invalid JSON login
        assert requests.post(
            f"{base_url}/auth/login",
            json={"email": "admin@iomt-soc.local", "password": "WrongPassword!"},
            timeout=5.0,
        ).status_code == 401
        assert requests.post(
            f"{base_url}/auth/login",
            json={"email": "nobody@iomt-soc.local", "password": ADMIN_PASSWORD},
            timeout=5.0,
        ).status_code == 401

        # Invalid OAuth2 form login (Swagger tokenUrl=/auth/token):
        # - wrong password -> 401
        # - unknown email -> 401
        # - bare username without email domain ('admin') MUST NOT match -> 401
        # - overlong password (>256 chars) -> 401 safely
        for bad_form in (
            {"username": "admin@iomt-soc.local", "password": "WrongPassword!", "grant_type": "password"},
            {"username": "nobody@iomt-soc.local", "password": ADMIN_PASSWORD, "grant_type": "password"},
            {"username": "admin", "password": ADMIN_PASSWORD, "grant_type": "password"},
            {"username": "admin@iomt-soc.local", "password": "X" * 300, "grant_type": "password"},
        ):
            r_bad_tok = requests.post(f"{base_url}/auth/token", data=bad_form, timeout=5.0)
            assert r_bad_tok.status_code == 401, f"Expected 401 for {bad_form}, got {r_bad_tok.status_code}"
            assert r_bad_tok.headers.get("www-authenticate") == "Bearer"

        # Valid logins via BOTH OAuth2 form (/auth/token) and JSON (/auth/login) for all 3 roles + /auth/me
        tokens = {}
        creds = [
            ("admin", "admin@iomt-soc.local", ADMIN_PASSWORD, "SOC Administrator"),
            ("analyst", "analyst@iomt-soc.local", ANALYST_PASSWORD, "Security Analyst"),
            ("viewer", "viewer@iomt-soc.local", VIEWER_PASSWORD, "SOC Auditor"),
        ]
        for role, email, pw, expected_name in creds:
            # 1. OAuth2 Password form (/auth/token, including case/whitespace tolerance)
            r_tok = requests.post(
                f"{base_url}/auth/token",
                data={"username": f"  {email.upper()} ", "password": pw, "grant_type": "password"},
                timeout=5.0,
            )
            assert r_tok.status_code == 200, r_tok.text
            tok_body = r_tok.json()
            assert tok_body["token_type"] == "bearer"
            assert tok_body["user"] == {"email": email, "name": expected_name, "role": role}
            assert "password" not in json.dumps(tok_body).lower()

            # 2. JSON endpoint (/auth/login)
            r_log = requests.post(f"{base_url}/auth/login", json={"email": email, "password": pw}, timeout=5.0)
            assert r_log.status_code == 200, r_log.text
            body = r_log.json()
            assert body["token_type"] == "bearer"
            assert body["user"] == {"email": email, "name": expected_name, "role": role}
            assert "password" not in json.dumps(body).lower()

            # Use OAuth2 /auth/token JWT to verify downstream protected routes
            tok = tok_body["access_token"]
            tokens[role] = {"Authorization": f"Bearer {tok}"}

            r_me = requests.get(f"{base_url}/auth/me", headers=tokens[role], timeout=5.0)
            assert r_me.status_code == 200
            assert r_me.json()["user"] == tok_body["user"]

        # Unauthenticated (missing Authorization), Basic auth, empty Bearer, invalid token, and expired token -> 401
        expired_tok = jwt.encode(
            {"sub": "admin", "role": "admin", "iat": 1000, "exp": 1001},
            dev_secret,
            algorithm="HS256",
        )
        for bad_hdr in (
            {},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Bearer "},
            {"Authorization": "Bearer invalid.jwt.token"},
            {"Authorization": f"Bearer {expired_tok}"},
        ):
            r_unauth = requests.get(f"{base_url}/auth/me", headers=bad_hdr, timeout=5.0)
            assert r_unauth.status_code == 401
            assert r_unauth.headers.get("www-authenticate") == "Bearer"
            assert requests.get(f"{base_url}/models", headers=bad_hdr, timeout=5.0).status_code == 401

        # Complete RBAC Endpoint Matrix
        matrix = [
            ("GET", "/health", None, {None: 200, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/auth/me", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/models", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/metrics/dashboard", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/predict/samples", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 403}),
            ("GET", "/replay/status", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/replay/events", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            ("GET", "/replay/alerts", None, {None: 401, "admin": 200, "analyst": 200, "viewer": 200}),
            (
                "POST",
                "/predict",
                {"model_id": "wustl_ehms__federated_iid", "input_mode": "raw_wustl", "features": sample_row},
                {None: 401, "admin": 200, "analyst": 200, "viewer": 403},
            ),
            (
                "POST",
                "/predict/batch",
                {"model_id": "wustl_ehms__federated_iid", "input_mode": "raw_wustl", "features": sample_batch},
                {None: 401, "admin": 200, "analyst": 200, "viewer": 403},
            ),
            (
                "POST",
                "/replay/start",
                {
                    "model_id": "wustl_ehms__federated_iid",
                    "source_dataset": "wustl_raw_test",
                    "input_mode": "raw_wustl",
                    "batch_size": 5,
                    "interval_ms": 100,
                    "max_records": 5,
                },
                {None: 401, "admin": 200, "analyst": 403, "viewer": 403},
            ),
            ("POST", "/replay/stop", None, {None: 401, "admin": 200, "analyst": 403, "viewer": 403}),
            ("GET", "/monitoring/system", None, {None: 401, "admin": 200, "analyst": 403, "viewer": 403}),
        ]

        for method, path, payload, expectations in matrix:
            for actor, expected_status in expectations.items():
                hdrs = tokens[actor] if actor is not None else {}
                resp = requests.request(method, f"{base_url}{path}", json=payload, headers=hdrs, timeout=5.0)
                assert resp.status_code == expected_status, (
                    f"{method} {path} for actor={actor}: expected {expected_status}, got {resp.status_code} ({resp.text})"
                )
        print("[PASS] A02: Complete HTTP JWT + RBAC matrix and OpenAPI Bearer scheme verified")
    finally:
        _stop_uvicorn(proc)

    # Production mode checks:
    # 1) Production with incomplete config fails safely (503)
    p_incomplete = _get_free_port()
    proc_inc = _start_uvicorn(p_incomplete, extra_env={"IOMT_ENV": "production"})
    try:
        r_inc = _wait_ready(f"http://127.0.0.1:{p_incomplete}", proc_inc, codes=(503,))
        assert r_inc.status_code == 503
        assert requests.get(f"http://127.0.0.1:{p_incomplete}/auth/mode", timeout=5.0).status_code == 503
    finally:
        _stop_uvicorn(proc_inc)

    # 2) Production with valid secret + provisioned user rejects default demo accounts
    p_prod = _get_free_port()
    prod_url = f"http://127.0.0.1:{p_prod}"
    prod_users = json.dumps([
        {"email": "prod-secops@hospital.example", "name": "Prod SecOps", "role": "admin", "password": "ProdStrongPassword!99"}
    ])
    proc_prod = _start_uvicorn(
        p_prod,
        extra_env={
            "IOMT_ENV": "production",
            "IOMT_JWT_SECRET": "prod-only-32plus-char-signing-secret-xyz!",
            "IOMT_USERS_JSON": prod_users,
        },
    )
    try:
        assert _wait_ready(prod_url, proc_prod).status_code == 200
        assert requests.get(f"{prod_url}/auth/mode", timeout=5.0).json()["demo_auth_enabled"] is False
        # Default demo account MUST be disabled in production (both JSON and OAuth2 token routes)
        assert requests.post(
            f"{prod_url}/auth/login",
            json={"email": "admin@iomt-soc.local", "password": ADMIN_PASSWORD},
            timeout=5.0,
        ).status_code == 401
        assert requests.post(
            f"{prod_url}/auth/token",
            data={"username": "admin@iomt-soc.local", "password": ADMIN_PASSWORD, "grant_type": "password"},
            timeout=5.0,
        ).status_code == 401
        # Provisioned production account MUST work via both /auth/login and OAuth2 /auth/token
        r_prod_login = requests.post(
            f"{prod_url}/auth/login",
            json={"email": "prod-secops@hospital.example", "password": "ProdStrongPassword!99"},
            timeout=5.0,
        )
        assert r_prod_login.status_code == 200
        assert r_prod_login.json()["user"]["role"] == "admin"
        r_prod_tok = requests.post(
            f"{prod_url}/auth/token",
            data={"username": "prod-secops@hospital.example", "password": "ProdStrongPassword!99"},
            timeout=5.0,
        )
        assert r_prod_tok.status_code == 200
        assert r_prod_tok.json()["user"]["role"] == "admin"
        print("[PASS] A03: Production mode fail-closed behavior and demo-account deactivation verified")
    finally:
        _stop_uvicorn(proc_prod)


if __name__ == "__main__":
    test_auth_service_unit_guards()
    test_http_jwt_and_rbac_matrix()
    print("\nALL Authentication & RBAC backend tests passed!")
