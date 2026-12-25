"""Server-owned capabilities. Browser state cannot select the operating mode."""

import os


def mode():
    setting = os.environ.get("SURVEYGUARD_MODE", "demo")
    return setting if setting in ("local", "demo") else "disabled"


def require_local():
    if mode() != "local":
        raise PermissionError("This operation requires the local research application.")
