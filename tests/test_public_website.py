"""
PURPOSE: Tests the safety of the public website (docker/website_server.py) and the demo passwords.
HOW:     Starts the real website server with production settings and sends real requests.
"""

import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.demo_passwords import load_demo_password

TEAM_PASSWORD = secrets.token_urlsafe(12)
ADMIN_PASSWORD = secrets.token_urlsafe(12)
ADDRESS_HEADER = "CF-Connecting-IP"
START_SERVER = (
    "import sys; from pathlib import Path; sys.path.insert(0, 'docker'); import website_server as w; "
    "w.WEBSITE_FOLDER = Path(sys.argv[1]); w.set_passwords(); "
    "import uvicorn; uvicorn.run(w.create_website(), host='127.0.0.1', port=int(sys.argv[2]), log_level='warning')"
)


def start_website(folder: Path, **settings) -> tuple:
    """PURPOSE: Starts the website server with production settings. OUTPUT: process, address."""
    (folder / "index.html").write_text("<!doctype html><title>IoMT</title>", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {name: value for name, value in os.environ.items() if not name.startswith("IOMT_")}
    env.update(IOMT_ENV="production", IOMT_CLIENT_IP_HEADER=ADDRESS_HEADER, **settings)
    process = subprocess.Popen(
        [sys.executable, "-c", START_SERVER, str(folder), str(port)],
        cwd=PROJECT_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return process, f"http://127.0.0.1:{port}"


def wait_until_ready(process: subprocess.Popen, url: str) -> requests.Response:
    for _ in range(120):
        assert process.poll() is None, "The website server stopped."
        try:
            return requests.get(f"{url}/api/health", timeout=2)
        except requests.RequestException:
            time.sleep(0.25)
    raise TimeoutError("The website server did not start.")


@pytest.fixture(scope="module")
def website(tmp_path_factory):
    process, url = start_website(
        tmp_path_factory.mktemp("website"), IOMT_TEAM_PASSWORD=TEAM_PASSWORD, IOMT_ADMIN_PASSWORD=ADMIN_PASSWORD
    )
    try:
        assert wait_until_ready(process, url).status_code == 200
        yield url
    finally:
        process.terminate()
        process.wait(timeout=15)


def login(url: str, role: str, password: str, address: str = "198.51.100.1") -> requests.Response:
    return requests.post(
        f"{url}/api/auth/login",
        json={"email": f"{role}@iomt-soc.local", "password": password},
        headers={ADDRESS_HEADER: address},
        timeout=10,
    )


def test_admin_needs_the_admin_password(website):
    assert login(website, "admin", TEAM_PASSWORD).status_code == 401
    assert login(website, "analyst", ADMIN_PASSWORD).status_code == 401
    status_for_role = {}
    for role, password in (("admin", ADMIN_PASSWORD), ("analyst", TEAM_PASSWORD), ("viewer", TEAM_PASSWORD)):
        token = login(website, role, password).json()["access_token"]
        answer = requests.get(
            f"{website}/api/monitoring/system", headers={"Authorization": f"Bearer {token}"}, timeout=10
        )
        status_for_role[role] = answer.status_code
    assert status_for_role == {"admin": 200, "analyst": 403, "viewer": 403}


def test_bot_is_blocked_but_other_visitors_can_sign_in(website):
    bot = "203.0.113.9"
    answers = [login(website, "viewer", f"wrong-{i}", bot).status_code for i in range(6)]
    assert answers == [401] * 5 + [429]
    assert login(website, "viewer", TEAM_PASSWORD, bot).status_code == 429
    assert login(website, "viewer", TEAM_PASSWORD, "198.51.100.2").status_code == 200


def test_public_website_hides_details_and_sends_safety_headers(website):
    for page in ("/api/docs", "/api/redoc", "/api/openapi.json"):
        assert requests.get(website + page, timeout=10).status_code == 404
    assert requests.get(f"{website}/api/auth/mode", timeout=10).json()["demo_auth_enabled"] is False
    for page in ("/", "/overview", "/api/health"):
        headers = requests.get(website + page, timeout=10).headers
        assert headers["strict-transport-security"].startswith("max-age=")
        assert "default-src 'self'" in headers["content-security-policy"]
        assert headers["x-frame-options"] == "DENY"


def test_broken_character_in_a_form_is_a_normal_error(website):
    token = login(website, "analyst", TEAM_PASSWORD).json()["access_token"]
    body = {"model_id": "ecu_ioht__fedlgbm_secagg_dp", "input_mode": "raw_dataset", "features": {"\ud800": 1}}
    answer = requests.post(
        f"{website}/api/predict", json=body, headers={"Authorization": f"Bearer {token}"}, timeout=10
    )
    assert answer.status_code == 400
    assert answer.json()["error"] == "bad_request"


@pytest.mark.parametrize("wrong_value", [None, [], {"a": 1}, True, ""])
def test_wrong_value_in_a_text_column_is_refused(website, wrong_value):
    token = login(website, "analyst", TEAM_PASSWORD).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    schemas = requests.get(f"{website}/api/models", headers=headers, timeout=10).json()["dataset_schemas"]
    features = {name: 1 for name in schemas["ecu_ioht"]["feature_names"]}
    body = {"model_id": "ecu_ioht__fedlgbm_secagg_dp", "input_mode": "raw_dataset"}
    good = requests.post(
        f"{website}/api/predict", json={**body, "features": {**features, "Protocol": "TCP"}}, headers=headers, timeout=10
    )
    assert good.status_code == 200, good.text
    wrong = requests.post(
        f"{website}/api/predict", json={**body, "features": {**features, "Protocol": wrong_value}}, headers=headers, timeout=10
    )
    assert wrong.status_code == 400, wrong.text


def test_broken_start_does_not_show_the_reason(tmp_path):
    empty_project = tmp_path / "project"
    empty_project.mkdir()
    process, url = start_website(tmp_path, IOMT_TEAM_PASSWORD=TEAM_PASSWORD, IOMT_PROJECT_ROOT=str(empty_project))
    try:
        health = wait_until_ready(process, url)
        assert health.status_code == 503
        assert health.json()["model_load_error"] == "Service initialization failed."
        assert login(url, "admin", TEAM_PASSWORD).status_code == 401  # no admin password, no admin account
        token = login(url, "analyst", TEAM_PASSWORD).json()["access_token"]
        answer = requests.get(f"{url}/api/models", headers={"Authorization": f"Bearer {token}"}, timeout=10)
        assert answer.status_code == 503
        assert answer.json()["detail"] == "This part of the website is not available right now."
    finally:
        process.terminate()
        process.wait(timeout=15)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"IOMT_TEAM_PASSWORD": "short"},
        {"IOMT_TEAM_PASSWORD": TEAM_PASSWORD, "IOMT_ADMIN_PASSWORD": "short"},
        {"IOMT_TEAM_PASSWORD": TEAM_PASSWORD, "IOMT_ADMIN_PASSWORD": TEAM_PASSWORD},
        {"IOMT_TEAM_PASSWORD": "x" * 73},
    ],
)
def test_website_does_not_start_with_unsafe_passwords(tmp_path, settings):
    process, _ = start_website(tmp_path, **settings)
    try:
        assert process.wait(timeout=30) == 1
    finally:
        process.kill()


def test_demo_passwords_are_random_and_stay_in_the_file(tmp_path):
    file = tmp_path / ".env.development.local"
    admin = load_demo_password("admin", file)
    viewer = load_demo_password("viewer", file)
    assert len(admin) >= 16 and admin != viewer
    assert load_demo_password("admin", file) == admin
    file.write_text("VITE_DEMO_ADMIN_PASSWORD='my own password'", encoding="utf-8")
    assert load_demo_password("admin", file) == "my own password"
    assert load_demo_password("analyst", file)
    assert load_demo_password("admin", file) == "my own password"


def test_demo_password_file_is_ignored_by_git():
    ignored = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "frontend/.env.*.local" in ignored and ".env" in ignored
