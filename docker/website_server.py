"""
PURPOSE: Runs the website and the backend together on one address. Used inside Docker.
WHY:     The team then needs only one link, and the browser needs no CORS rule.
HOW:     /api/...        goes to the backend, for example /api/health
         everything else is a file of the built website

VIVA: How does the public website protect the accounts?
      The demo accounts are switched off there. The team chooses its own passwords, which are
      saved only in the settings of the hosting service. In memory we keep only bcrypt hashes.
VIVA: Why does the admin have a different password?
      Only the admin may start the replay and open the System page. With one password for
      everybody, everybody would be an admin.
"""

import json
import os
from pathlib import Path
import secrets
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.security import is_production
from backend.services.auth import AuthConfigurationError, hash_password

WEBSITE_FOLDER = PROJECT_ROOT / "website"
MIN_PASSWORD_LENGTH = 10
ADMIN_ACCOUNT = {"email": "admin@iomt-soc.local", "name": "Team Admin", "role": "admin"}
TEAM_ACCOUNTS = [
    {"email": "analyst@iomt-soc.local", "name": "Team Analyst", "role": "analyst"},
    {"email": "viewer@iomt-soc.local", "name": "Team Viewer", "role": "viewer"},
]


def read_password(setting: str) -> str:
    """PURPOSE: Reads one password from the settings, and removes it there. Stops if it is too short."""
    password = os.environ.pop(setting, "").strip()
    if len(password) < MIN_PASSWORD_LENGTH:
        sys.exit(f"Set {setting} to a password of at least {MIN_PASSWORD_LENGTH} characters.")
    return password


def set_passwords() -> None:
    """
    PURPOSE: On the public website, gives the accounts the passwords from the settings.
    HOW:     analyst and viewer use IOMT_TEAM_PASSWORD, the admin uses IOMT_ADMIN_PASSWORD.
             If there is no admin password, the admin account does not exist.
    """
    if not is_production():
        return
    if not os.environ.get("IOMT_JWT_SECRET"):
        # A new random key at every start. People then have to sign in again after a restart.
        os.environ["IOMT_JWT_SECRET"] = secrets.token_urlsafe(48)
    if os.environ.get("IOMT_USERS_JSON"):
        return

    team_password = read_password("IOMT_TEAM_PASSWORD")
    accounts = [(account, team_password) for account in TEAM_ACCOUNTS]
    if os.environ.get("IOMT_ADMIN_PASSWORD", "").strip():
        admin_password = read_password("IOMT_ADMIN_PASSWORD")
        if admin_password == team_password:
            sys.exit("IOMT_ADMIN_PASSWORD must be different from IOMT_TEAM_PASSWORD.")
        accounts.append((ADMIN_ACCOUNT, admin_password))
    else:
        print("The admin account is off. Set IOMT_ADMIN_PASSWORD to switch it on.", flush=True)

    try:
        users = [{**account, "password_hash": hash_password(password).decode()} for account, password in accounts]
    except AuthConfigurationError as error:
        sys.exit(str(error))
    os.environ["IOMT_USERS_JSON"] = json.dumps(users)


class WebsiteFiles(StaticFiles):
    """
    PURPOSE: Sends the files of the built website.
    WHY:     /overview or /replay are pages inside React, not files. For them we send
             index.html, and React then shows the right page.
    """

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as error:
            is_page = "." not in Path(path).name
            if error.status_code == 404 and is_page:
                return await super().get_response("index.html", scope)
            raise


def create_website() -> Starlette:
    """PURPOSE: Joins the backend and the website files into one application."""
    # Imported here, because the backend reads its settings when it is imported.
    from backend.main import app as backend
    from backend.security import SecurityHeadersMiddleware

    return Starlette(
        routes=[Mount("/api", app=backend), Mount("/", app=WebsiteFiles(directory=WEBSITE_FOLDER, html=True))],
        middleware=[Middleware(SecurityHeadersMiddleware)],
        # Starts and stops the backend services (models, replay) together with this application.
        lifespan=lambda _: backend.router.lifespan_context(backend),
    )


if __name__ == "__main__":
    set_passwords()
    uvicorn.run(create_website(), host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), server_header=False)
