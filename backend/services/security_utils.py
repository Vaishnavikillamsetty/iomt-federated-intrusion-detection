"""
PURPOSE: Hides folder names of our computer in everything that is sent to the website.
WHY:     An error text such as "C:/Users/name/project/..." would tell an attacker about
         our computer.
"""

import os
from pathlib import Path, PureWindowsPath
import re
from typing import Iterable, List, Optional


_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_WINDOWS_UNC_RE = re.compile(r"\\\\[^\s'\"]+")
_UNIX_PATH_RE = re.compile(r"/(?:Users|home|tmp|var|etc|opt|app|srv|root)[^\s'\"]+")


def sanitize_error_message(exc: Exception, sensitive_paths: Iterable[Path] = ()) -> str:
    """
    PURPOSE: Gives the error text with every folder path changed to <redacted_path>.
    INPUT:   exc - the error, sensitive_paths - folders that we know must be hidden
    """
    msg = f"{type(exc).__name__}: {exc}"
    candidates: List[str] = []
    for raw_p in sensitive_paths:
        if raw_p is None:
            continue
        for path in (raw_p, raw_p.resolve()):
            candidates.append(str(path))
            candidates.append(path.as_posix())  # the same path written with "/"

    # Longest path first. Otherwise a part of a longer path would be left over.
    for s in sorted({c for c in candidates if c}, key=len, reverse=True):
        msg = msg.replace(s, "<redacted_path>")

    msg = _WINDOWS_UNC_RE.sub("<redacted_path>", msg)
    msg = _WINDOWS_DRIVE_RE.sub("<redacted_path>", msg)
    msg = _UNIX_PATH_RE.sub("<redacted_path>", msg)
    return msg


def to_relative_artifact_path(path_str: str, project_root: Optional[Path]) -> str:
    """PURPOSE: Shows only the path inside the project, for example "models/fedlgbm/..."."""
    # PureWindowsPath understands both "/" and "\\", so the file name is found on every computer.
    file_name = PureWindowsPath(path_str).name
    raw = Path(path_str)
    is_foreign_windows_path = os.name != "nt" and _WINDOWS_DRIVE_RE.match(path_str)
    if project_root is not None and not is_foreign_windows_path:
        try:
            resolved_path = raw.resolve()
            resolved_root = project_root.resolve()
            if resolved_path.is_relative_to(resolved_root):
                return resolved_path.relative_to(resolved_root).as_posix()
        except OSError:
            pass
    return f"<external>/{file_name}"
