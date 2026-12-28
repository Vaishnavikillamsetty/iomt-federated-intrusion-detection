"""
PURPOSE: Runs the website and the backend together on one address. Used inside Docker.
WHY:     The team then needs only one link, and the browser needs no CORS rule.
HOW:     /api/...        goes to the backend, for example /api/health
         everything else is a file of the built website

VIVA: How does the public website protect the accounts?
      The demo passwords can be read on GitHub, so they are switched off there. The team
      chooses its own password, which is saved only in the settings of the hosting service.
"""

import json
import os
from pathlib import Path
import sys

import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEBSITE_FOLDER = PROJECT_ROOT / "website"
MIN_TEAM_PASSWORD_LENGTH = 10
TEAM_ACCOUNTS = [
    {"email": "admin@iomt-soc.local", "name": "Team Admin", "role": "admin"},
    {"email": "analyst@iomt-soc.local", "name": "Team Analyst", "role": "analyst"},
    {"email": "viewer@iomt-soc.local", "name": "Team Viewer", "role": "viewer"},
]


def set_team_password() -> None:
    """PURPOSE: On the public website, gives the three accounts the password of the team."""
    is_public = os.environ.get("IOMT_ENV", "").strip().lower() == "production"
    if not is_public or os.environ.get("IOMT_USERS_JSON"):
        return
    password = os.environ.pop("IOMT_TEAM_PASSWORD", "").strip()
    if len(password) < MIN_TEAM_PASSWORD_LENGTH:
        sys.exit(f"Set IOMT_TEAM_PASSWORD to a password of at least {MIN_TEAM_PASSWORD_LENGTH} characters.")
    os.environ["IOMT_USERS_JSON"] = json.dumps([{**account, "password": password} for account in TEAM_ACCOUNTS])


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
    sys.path.insert(0, str(PROJECT_ROOT))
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
    set_team_password()
    uvicorn.run(create_website(), host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
