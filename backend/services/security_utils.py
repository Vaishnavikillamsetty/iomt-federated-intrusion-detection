"""
Shared Security Utilities for Backend Path Redaction and Safe Artifact Exposure.
"""

from pathlib import Path
import re
from typing import Iterable, List, Optional


_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:\\[^\s'\"]+")
_WINDOWS_UNC_RE = re.compile(r"\\\\[^\s'\"]+")
_UNIX_PATH_RE = re.compile(r"/(?:Users|home|tmp|var|etc|opt|app|srv|root)[^\s'\"]+")


def sanitize_error_message(exc: Exception, sensitive_paths: Iterable[Path] = ()) -> str:
    """Strips local/server filesystem paths from exception strings before API exposure."""
    msg = f"{type(exc).__name__}: {exc}"
    candidates: List[str] = []
    for raw_p in sensitive_paths:
        if raw_p is None:
            continue
        for variant in (raw_p,):
            s = str(variant)
            if s:
                candidates.append(s)
            candidates.append(variant.as_posix())
            try:
                resolved = variant.resolve()
                candidates.append(str(resolved))
                candidates.append(resolved.as_posix())
            except OSError:
                pass

    # Replace longest paths first so subpaths don't leave fragments behind.
    for s in sorted({c for c in candidates if c}, key=len, reverse=True):
        msg = msg.replace(s, "<redacted_path>")

    msg = _WINDOWS_UNC_RE.sub("<redacted_path>", msg)
    msg = _WINDOWS_DRIVE_RE.sub("<redacted_path>", msg)
    msg = _UNIX_PATH_RE.sub("<redacted_path>", msg)
    return msg


def to_relative_artifact_path(path_str: str, project_root: Optional[Path]) -> str:
    """Converts internal artifact paths to project-relative POSIX paths for HTTP responses."""
    raw = Path(path_str)
    if project_root is not None:
        try:
            resolved_path = raw.resolve()
            resolved_root = project_root.resolve()
            if resolved_path.is_relative_to(resolved_root):
                return resolved_path.relative_to(resolved_root).as_posix()
        except OSError:
            pass
    return f"<external>/{raw.name}"
