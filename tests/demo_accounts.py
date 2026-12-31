"""
PURPOSE: Random demo passwords for the tests.
WHY:     No password is written in the code. The test servers read them from the environment.
"""

import os
import secrets

for _role in ("ADMIN", "ANALYST", "VIEWER"):
    os.environ.setdefault(f"IOMT_DEMO_{_role}_PASSWORD", secrets.token_urlsafe(12))

ADMIN_PASSWORD = os.environ["IOMT_DEMO_ADMIN_PASSWORD"]
ANALYST_PASSWORD = os.environ["IOMT_DEMO_ANALYST_PASSWORD"]
VIEWER_PASSWORD = os.environ["IOMT_DEMO_VIEWER_PASSWORD"]
