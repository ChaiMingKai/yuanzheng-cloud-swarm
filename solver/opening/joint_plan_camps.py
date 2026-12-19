"""Route the first carrier to camps before assigning the second merit tour."""

from __future__ import annotations

from random import Random

from solver.macro.access_tours import _pave, _propose
from solver.macro.sector import execute_live_coupled_wm_harvest


def assign_remote(start, jobs):
    """Offer a third paving crew in exchange for using spare merit locally.

    The second tower must still cover all remaining high-value targets.
    Appending job prefixes from the carrier's region gives this team a way
    out of the component and lets another crew reach a camp sooner.
    """
    m = start.mm
    carrier = [t.team_id for t in start.s.teams if start.team_has_wm(t.team_id)]
    if len(carrier) != 1:
        return
    hot = carrier[0]
    rem = sum(n for t, n in m.wm_towers if t not in start.s.occupied_tiles)
    if rem < len(set(m.wm_super_targets) - start.s.occupied_tiles):
        return
    local = m.bfs_dist(start.s.team(hot).tile_id)
    choices = sorted(
        set(m.camps).intersection(local) - start.s.occupied_tiles, key=lambda u: (local[u], u)
    )
    if not choices:
        return
    scopes = [[choices[0]]]
    if len(choices) > 1:
        scopes.extend((choices, choices[-1:]))
    for scope in scopes:
        result = {t: [v for v in seq if v not in scope] for t, seq in jobs.items()}
        result[hot] = list(scope)
        yield result


def camp_tours(start, *, seed, tries=10, keep=4):
    """Compete deadline rewards with the opportunity cost of merit charges."""
    m = start.mm
    rng = Random(seed)
    seen = set()
    pool = []
    index = 0
    for jobs in _propose(start, rng, tries, supply_exits=True):
        schemes = list(assign_remote(start, jobs))
        rng.shuffle(schemes)
        for seq in schemes[:2]:
            index += 1
            key = tuple((k, tuple(v)) for k, v in seq.items())
            if key in seen:
                continue
            seen.add(key)
            params = (
                rng.choice((1.5, 2.5, 4.5, 6.0)),
                rng.choice((0.65, 0.85, 1.1)),
                rng.choice((8, 10, 13)),
                rng.randrange(2),
            )
            b = _pave(start, seq, *params)
            if b is None:
                continue
            occ = b.s.occupied_tiles
            need = set(m.wm_super_targets) - occ
            if any(not occ.intersection(m.G[u]) for u in need):
                continue
            entry = min(
                (
                    b.occ_portal_plan(b.s.team(t).tile_id, u)[0]
                    for t in seq
                    for u, _ in m.wm_towers
                    if u not in occ and not b.team_has_wm(t)
                ),
                default=10**9,
            )
            loss = sum(
                max(0, m.post_cost[u] - m.base_exp[u] / m.marginal_ev_cutoff)
                for u in occ - start.s.occupied_tiles
                if u not in m.camps and u not in m.portals
            )
            loss += sum(m.post_cost[u] for u in (occ - start.s.occupied_tiles) & m.portals.keys()) / 2
            value = b.camp_food_gained + b.supply_saved - loss - b.total_otm - entry
            value += (
                b.wm_gained + sum(b.team_wm_remaining(t) * m.max_normal_wm for t in seq)
            ) / m.marginal_ev_cutoff
            pool.append((value, index, b, seq, params))
    for value, i, b, seq, params in sorted(pool, reverse=True)[:keep]:
        if execute_live_coupled_wm_harvest(b, allow_l5_bridge=True):
            yield b, {"index": i, "jobs": seq, "prices": params, "score": value}
