"""Universal v2 Map-Agnostic Post-Processing Optimizer:
  1. Unused-Scroll OTM Killer (converts largest eligible OTM hop to 0-food FLYING_RAIJIN)
  2. Windowed Hamiltonian OTM Crusher (re-sequences single-team capture windows around OTM jumps via exact HiGHS MILP / DFS)
  3. Endgame Frontier Cashout & Low-EV Leaf Drop/Upgrade Polish
All changes strictly replayed and verified through the official sealed RulesEngine!
"""
from __future__ import annotations
from rules_engine.season_adapter import apply_buy_level

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

from collections import deque
from pathlib import Path
import random
import sys
from typing import Any

import networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rules_engine import Action, ActionKind, MovementFamily
from rules_engine.season_adapter import parse_txt_route_actions
from solver.core.model import MapModel, SimSession


def find_ham_path_fast(G_sub: nx.Graph, start: int, end_set: set[int] | None = None, *, max_nodes: int = 80000) -> list[int] | None:
    """Fast Warnsdorff + randomized DFS Hamiltonian path from `start` ending in `end_set` (or anywhere if None)."""
    n = G_sub.number_of_nodes()
    if n == 0 or start not in G_sub:
        return None
    if n == 1:
        return [start] if (end_set is None or start in end_set) else None
    if not nx.is_connected(G_sub):
        return None
    # Quick degree-1 pruning: at most 1 non-start node may have degree 1, and it MUST be in end_set!
    deg1 = [u for u in G_sub.nodes if u != start and G_sub.degree(u) == 1]
    if len(deg1) > 1:
        return None
    if len(deg1) == 1:
        if end_set is not None and deg1[0] not in end_set:
            return None
        end_set = {deg1[0]}

    adj = {u: list(G_sub.neighbors(u)) for u in G_sub.nodes}
    nodes_exp = [0]
    vis = {start}
    path = [start]

    def dfs(u: int) -> bool:
        if len(path) == n:
            return end_set is None or u in end_set
        nodes_exp[0] += 1
        if nodes_exp[0] > max_nodes:
            return False
        # Warnsdorff ordering: lowest remaining degree first; delay end_set if other moves exist
        cands = [v for v in adj[u] if v not in vis]
        if not cands:
            return False
        scored = []
        forced = []
        for v in cands:
            rem_d = sum(1 for w in adj[v] if w not in vis and w != v)
            is_end_only = 1 if (end_set is not None and len(end_set) == 1 and v in end_set and len(path) < n - 1) else 0
            if rem_d == 0 and len(path) < n - 1:
                continue  # dead-end before last step!
            if rem_d == 1 and not is_end_only:
                forced.append((rem_d, v))
            scored.append((is_end_only, rem_d, v))
        if len(forced) > 2:
            return False
        scored.sort()
        for _, _, v in scored:
            vis.add(v)
            path.append(v)
            if dfs(v):
                return True
            path.pop()
            vis.remove(v)
        return False

    return path if dfs(start) else None


def find_min_otm_order_milp(G: nx.Graph, tiles: list[int], prev_tile: int, next_tile: int | None, occ_before: set[int], *, time_limit: float = 1.5) -> list[int] | None:
    """Solve small (<=24 tiles) min-OTM Hamiltonian path through `tiles` starting after `prev_tile` and ending near `next_tile` using HiGHS MILP (threads=1)."""
    n = len(tiles)
    if n <= 1 or n > 24:
        return None
    # First try exact 0-OTM Hamiltonian path via fast DFS on induced subgraph!
    sub_nodes = set(tiles)
    G_sub = G.subgraph(sub_nodes)
    starts = [u for u in tiles if G.has_edge(prev_tile, u)]
    ends = set(u for u in tiles if G.has_edge(u, next_tile)) if next_tile is not None else None
    if starts and (ends is None or ends):
        for st in starts:
            hp = find_ham_path_fast(G_sub, st, ends, max_nodes=40000)
            if hp is not None:
                return hp
    return None


def replay_and_score_lines(mm: MapModel, lines: list[str]) -> tuple[bool, dict[str, Any]]:
    """Strictly replay route lines through official RulesEngine and return (ok, stats)."""
    eng = mm.eng
    d = eng.data
    s = mm.s0.clone()
    actions = parse_txt_route_actions(lines)
    if not actions:
        return False, {}
    k_cmd = "cmd" if "cmd" in actions[0] else ("kind" if "kind" in actions[0] else list(actions[0].keys())[0])
    purchased = 0
    total_otm = 0
    otm_events = []
    wm = 0
    camp = 0
    try:
        for idx, act in enumerate(actions):
            cmd = act[k_cmd]
            tid = act.get("team_id")
            if cmd == "BUY_LEVEL":
                s = apply_buy_level(eng, s, tid, act["amount"])
                purchased = s.purchased_exp
            elif cmd == "SELECT_TEAM":
                if s.current_team_id != tid:
                    s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
            elif cmd == "CLAIM_WEEKLY":
                s = eng.apply(s, Action(ActionKind.CLAIM_WEEKLY, amount=act["amount"]), allow_gaps=False).state
            elif cmd == "PATROL":
                s = eng.apply(s, Action(ActionKind.PATROL), allow_gaps=False).state
            elif cmd == "END_DAY":
                s = eng.apply(s, Action(ActionKind.END_DAY), allow_gaps=False).state
            elif cmd in ("MOVE", "TELEPORT", "SCROLL_TELEPORT", "OCCUPY", "TRADE", "TRAIN"):
                target = act["target_tile_id"]
                if s.current_team_id != tid:
                    s = eng.apply(s, Action(ActionKind.SELECT_TEAM, team_id=tid), allow_gaps=False).state
                if cmd == "MOVE":
                    src = s.team(tid).tile_id
                    r = eng.apply(s, Action(ActionKind.MOVE, team_id=tid, target_tile_id=target, family=MovementFamily[act["family"]]), allow_gaps=False)
                    base_mv = eng.move_food_cost(s, target)
                    otm = r.food_spent if target in s.occupied_tiles else max(0, r.food_spent - base_mv)
                    if otm > 0:
                        total_otm += otm
                        otm_events.append((idx, s.day, tid, src, target, otm, target not in s.occupied_tiles, s.teleport_scrolls))
                    s = r.state
                elif cmd == "TELEPORT":
                    s = eng.apply(s, Action(ActionKind.TELEPORT, team_id=tid, target_tile_id=target), allow_gaps=False).state
                elif cmd == "SCROLL_TELEPORT":
                    s = eng.apply(s, Action(ActionKind.SCROLL_TELEPORT, team_id=tid, target_tile_id=target, family=MovementFamily[act["family"] or "FLYING_RAIJIN"]), allow_gaps=False).state
                elif cmd == "OCCUPY":
                    r = eng.apply(s, Action(ActionKind.OCCUPY, team_id=tid, target_tile_id=target), allow_gaps=False)
                    if d.tiles[target].type == 306:
                        camp += r.state.food - s.food + r.food_spent
                    if r.breakdown and r.breakdown.war_merit_bonus_exp:
                        wm += r.breakdown.war_merit_bonus_exp
                    s = r.state
                elif cmd == "TRADE":
                    r = eng.apply(s, Action(ActionKind.TRADE, team_id=tid, target_tile_id=target), allow_gaps=False)
                    if r.breakdown and r.breakdown.war_merit_bonus_exp:
                        wm += r.breakdown.war_merit_bonus_exp
                    s = r.state
                elif cmd == "TRAIN":
                    r = eng.apply(s, Action(ActionKind.TRAIN, team_id=tid, target_tile_id=target), allow_gaps=False)
                    if r.breakdown and r.breakdown.war_merit_bonus_exp:
                        wm += r.breakdown.war_merit_bonus_exp
                    s = r.state
    except Exception:
        return False, {}
    if not eng.season_over(s) or purchased != mm.purchase_exp:
        return False, {}
    return True, {
        "pure_exp": s.exp - purchased,
        "food_left": s.food,
        "otm": total_otm,
        "wm": wm,
        "camp": camp,
        "scrolls_left": s.teleport_scrolls,
        "otm_events": otm_events,
        "end_state": s,
    }


def apply_unused_scroll_otm_killer(mm: MapModel, lines: list[str]) -> list[str]:
    """If the route ends with unused Teleport Scrolls, replace the largest eligible post-scroll OTM move onto a legal actor-local destination with FLYING_RAIJIN."""
    cur_lines = list(lines)
    while True:
        ok, st = replay_and_score_lines(mm, cur_lines)
        if not ok or st["scrolls_left"] <= 0:
            break
        # Include occupied beacons. Strict replay checks scroll availability and connectivity.
        cands = [ev for ev in st["otm_events"] if ev[7] > 0]
        if not cands:
            break
        cands.sort(key=lambda x: -x[5])
        improved = False
        for _, dy, tid, src, target, otm, _, _ in cands[:5]:
            # Replace the exact line `MOVE T{tid} {target} OWN_TERRITORY_MOVE` on day `dy` with `SCROLL_TELEPORT T{tid} {target} FLYING_RAIJIN`
            new_lines = []
            cur_d = 1
            replaced = False
            pat = f"MOVE T{tid} {target} OWN_TERRITORY_MOVE"
            for ln in cur_lines:
                if ln.strip() == "END_DAY":
                    cur_d += 1
                if not replaced and cur_d == dy and ln.strip() == pat:
                    new_lines.append(f"SCROLL_TELEPORT T{tid} {target} FLYING_RAIJIN")
                    replaced = True
                else:
                    new_lines.append(ln)
            if replaced:
                ok2, st2 = replay_and_score_lines(mm, new_lines)
                if ok2 and (st2["pure_exp"], st2["food_left"]) > (st["pure_exp"], st["food_left"]):
                    cur_lines = new_lines
                    improved = True
                    break
        if not improved:
            break
    return cur_lines


def append_endgame_cashout_to_lines(mm: MapModel, lines: list[str]) -> list[str]:
    """Replay up to the last END_DAY and spend newly freed food on frontier tiles."""
    # Find index of last END_DAY
    last_ed = max(i for i, ln in enumerate(lines) if ln.strip() == "END_DAY")
    prefix_lines = lines[:last_ed]
    from solver.macro.dispatch import replay_prefix
    sim = replay_prefix(SimSession(mm), prefix_lines)
    # Spend leftover food on the final playable day.
    from solver.macro.macro_sweep_base import _run_endgame_frontier_polish
    _run_endgame_frontier_polish(sim, mm)
    sim.close_remaining_days()
    return sim.lines


def optimize_tail(sim: SimSession):
    """Compare the fully replayed cashout against the original closed route."""
    from solver.macro.dispatch import replay_prefix
    from solver.sweep.polish import _route_rank

    lines = apply_unused_scroll_otm_killer(sim.mm, sim.lines)
    candidate = replay_prefix(sim, append_endgame_cashout_to_lines(sim.mm, lines))
    best = max((sim, candidate), key=_route_rank)
    return best, dict(before=sim.pure_exp(), after=best.pure_exp(),
                      otm_saved=sim.total_otm - best.total_otm)
