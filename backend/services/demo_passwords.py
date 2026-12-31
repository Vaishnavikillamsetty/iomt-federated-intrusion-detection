"""
PURPOSE: Keeps the passwords of the three demo accounts on this computer only.
WHY:     The project is public on GitHub. A password in the code can be read by everyone.
HOW:     1. look for the file frontend/.env.development.local (Git ignores this file)
         2. if a password is missing there, make a random one and save it
         3. the backend reads the file, and the website uses it for its demo buttons

VIVA: Where are the demo passwords?
      In one file on our own computer. Every computer makes its own random passwords.
"""

import os
from pathlib import Path
import secrets
from typing import Dict

PASSWORD_FILE = Path(__file__).resolve().parents[2] / "frontend" / ".env.development.local"
FILE_HEADER = (
    "# Demo passwords of this computer. Made by the backend. Never put this file on GitHub.\n"
    "# You may change a password here. Then start the backend again.\n"
)


def _setting_name(role: str) -> str:
    """PURPOSE: The name in the file. Vite only gives names that start with VITE_ to the website."""
    return f"VITE_DEMO_{role.upper()}_PASSWORD"


def _read_settings(path: Path) -> Dict[str, str]:
    """PURPOSE: Reads the lines NAME=value of the file. OUTPUT: empty if there is no file."""
    if not path.exists():
        return {}
    settings = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        if separator and not name.strip().startswith("#"):
            settings[name.strip()] = value.strip().strip("\"'")
    return settings


def load_demo_password(role: str, path: Path = PASSWORD_FILE) -> str:
    """
    PURPOSE: Gives the demo password of one role, and makes it if it does not exist yet.
    INPUT:   role - "admin", "analyst" or "viewer"
    """
    name = _setting_name(role)
    saved = _read_settings(path).get(name)
    if saved:
        return saved

    password = secrets.token_urlsafe(12)
    old_text = path.read_text(encoding="utf-8-sig") if path.exists() else FILE_HEADER
    if not old_text.endswith("\n"):
        old_text += "\n"
    path.write_text(f"{old_text}{name}={password}\n", encoding="utf-8")
    os.chmod(path, 0o600)  # only the owner may read it (Windows ignores this)
    return password
