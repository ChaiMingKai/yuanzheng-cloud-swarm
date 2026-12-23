"""Small, headless window-state helpers for the Simulator entrypoint."""
from __future__ import annotations

import sys


def maximize_window(window, *, platform: str | None = None) -> bool:
    """Maximize the Simulator on Windows; otherwise leave the window unchanged.

    Tk uses ``state('zoomed')`` for a maximized top-level window on Windows.
    Failure is intentionally non-fatal: unsupported environments simply keep
    the normal window geometry.
    """
    current = sys.platform if platform is None else platform
    if not str(current).lower().startswith("win"):
        return False
    try:
        window.state("zoomed")
    except Exception:
        return False
    return True
