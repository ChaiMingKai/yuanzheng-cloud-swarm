"""Layer 2 compatibility facade delegating anytime LNS calls to `solver.search_core.lns_engine`."""
from __future__ import annotations

from solver.search_core.lns_engine import propose_lns_windows, run_anytime_search

__all__ = ["propose_lns_windows", "run_anytime_search"]
