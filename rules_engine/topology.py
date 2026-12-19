"""The ordinary-movement graph of Map28, and the components it falls into.

Why this module exists
----------------------
Walkable tiles under hex adjacency fall into disconnected components that are
entered through **fixed teleports** (or Flying Raijin to an already-occupied
frontier). Separating the two graphs prevents teleport links from silently
becoming ordinary-movement edges:

``ordinary movement graph``
    walkable tiles, hex adjacency, **teleport links excluded**.

``expansion / reachability graph``
    the same edges **plus** every configured teleport pair as a free edge. That
    one lives in `solver.reachability` for upper-bound computations.

The components
--------------
Map28's 1452 walkable tiles fall into **5 components** under ordinary movement.
Every one of the 8 configured teleport pairs joins two *different* components.

`canonical/map.json` records the same partition from the extraction side under
``regions_normal_adjacency_only``; `MovementGraph.matches_canonical_regions`
checks that this module and the canonical layer have not drifted apart.

Path length
-----------
`path_steps(a, b)` counts **edges** on a shortest ordinary-movement path -- the
number of grids entered, i.e. ``len(path) - 1``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping

#: How `path_steps` counts, stated once so the policy, the report and the tests
#: all quote the same string instead of paraphrasing it.
PATH_LENGTH_DEFINITION = "MOVEMENT_GRAPH_SHORTEST_PATH_EDGES"
PATH_LENGTH_MEANING = (
    "number of EDGES on a shortest path over the ordinary-movement graph "
    "(= number of grids entered = len(path) - 1 when the path includes the source)")
PATH_LENGTH_STATUS = "SERVER_AUTHORITATIVE"


@dataclass
class MovementGraph:
    """Ordinary movement over Map28.  Teleport links are NOT edges here.

    Built once per engine and shared, because the map is static: every
    per-state question (frontier, ownership, Food) is answered by the caller,
    never by this object.
    """
    neighbours: Mapping[int, tuple[int, ...]]
    walkable: frozenset[int]
    #: tile -> component index, ordinary movement only
    component_of: Mapping[int, int]
    #: component index -> its tiles
    components: tuple[frozenset[int], ...]
    #: endpoint -> paired endpoint.  Recorded so the *separation* can be
    #: asserted; deliberately never consulted by `path_steps` or `same_component`.
    teleport_links: Mapping[int, int] = field(default_factory=dict)
    _dist: dict[int, dict[int, int]] = field(default_factory=dict, repr=False)

    # -------------------------------------------------------------- build
    @classmethod
    def from_data(cls, data) -> "MovementGraph":
        neigh = {tid: tuple(t.normal_neighbors_walkable) for tid, t in data.tiles.items()}
        walk = frozenset(tid for tid, t in data.tiles.items() if t.walkable)
        comp_of: dict[int, int] = {}
        comps: list[frozenset[int]] = []
        for tid in sorted(walk):
            if tid in comp_of:
                continue
            idx = len(comps)
            seen = {tid}
            dq = deque([tid])
            while dq:
                cur = dq.popleft()
                for nxt in neigh.get(cur, ()):
                    if nxt in walk and nxt not in seen:
                        seen.add(nxt)
                        dq.append(nxt)
            for t in seen:
                comp_of[t] = idx
            comps.append(frozenset(seen))
        return cls(neighbours=neigh, walkable=walk, component_of=comp_of,
                   components=tuple(comps), teleport_links=dict(data.teleport_map))

    # ------------------------------------------------------------ queries
    def same_component(self, a: int, b: int) -> bool:
        """Can ordinary movement get from `a` to `b` at all, ignoring ownership?"""
        ca = self.component_of.get(a)
        cb = self.component_of.get(b)
        return ca is not None and ca == cb

    def distances_from(self, source: int) -> dict[int, int]:
        """BFS over ordinary movement edges only.  Memoised per source tile."""
        hit = self._dist.get(source)
        if hit is not None:
            return hit
        dist: dict[int, int] = {source: 0} if source in self.walkable else {}
        dq = deque(dist)
        while dq:
            cur = dq.popleft()
            d = dist[cur] + 1
            for nxt in self.neighbours.get(cur, ()):
                if nxt in self.walkable and nxt not in dist:
                    dist[nxt] = d
                    dq.append(nxt)
        self._dist[source] = dist
        return dist

    def path_steps(self, a: int, b: int) -> int | None:
        """Shortest ordinary-movement distance in EDGES, or None if in different components."""
        if a == b:
            return 0
        return self.distances_from(a).get(b)

    def shortest_path(self, a: int, b: int) -> tuple[int, ...] | None:
        """One shortest path INCLUDING both endpoints, or None.

        Deterministic: neighbours are visited in canonical order and the first
        predecessor found wins, so a replay reproduces the same route.
        """
        if a not in self.walkable or b not in self.walkable:
            return None
        if a == b:
            return (a,)
        prev: dict[int, int] = {a: a}
        dq = deque([a])
        while dq:
            cur = dq.popleft()
            for nxt in self.neighbours.get(cur, ()):
                if nxt in self.walkable and nxt not in prev:
                    prev[nxt] = cur
                    if nxt == b:
                        out = [b]
                        while out[-1] != a:
                            out.append(prev[out[-1]])
                        return tuple(reversed(out))
                    dq.append(nxt)
        return None

    # --------------------------------------------------------- teleports
    def teleport_pairs(self) -> tuple[tuple[int, int], ...]:
        """The configured pairs, each listed once, low endpoint first."""
        return tuple(sorted({(min(a, b), max(a, b)) for a, b in self.teleport_links.items()}))

    def cross_component_teleports(self) -> tuple[tuple[int, int, int, int], ...]:
        """(a, b, component(a), component(b)) for every pair joining two components."""
        out = []
        for a, b in self.teleport_pairs():
            ca, cb = self.component_of.get(a), self.component_of.get(b)
            if ca is not None and cb is not None and ca != cb:
                out.append((a, b, ca, cb))
        return tuple(out)

    def component_summary(self) -> tuple[dict, ...]:
        return tuple({"index": i, "size": len(c), "example_tiles": sorted(c)[:8]}
                     for i, c in enumerate(self.components))

    def matches_canonical_regions(self, data) -> bool:
        """Does this partition agree with `canonical/map.json`?

        The canonical file was produced by the extraction tooling and this graph
        by the rules engine; they must not drift.  Compared by tile membership
        rather than by index, because the two sides number their components
        independently.
        """
        canon = data.map.get("regions_normal_adjacency_only") or []
        mine = sorted(len(c) for c in self.components)
        theirs = sorted(int(r["size"]) for r in canon)
        if mine != theirs:
            return False
        for r in canon:
            examples = [int(t) for t in r["example_tiles"]]
            if not examples:
                continue
            idx = self.component_of.get(examples[0])
            if idx is None or any(self.component_of.get(t) != idx for t in examples):
                return False
            if len(self.components[idx]) != int(r["size"]):
                return False
        return True


def frontier_of(occupied: Iterable[int], graph: MovementGraph) -> set[int]:
    """Unoccupied walkable tiles adjacent to at least one occupied tile.

    The *expansion frontier*: the only unoccupied tiles an occupation or a
    Flying Raijin landing may target.
    """
    occ = set(occupied)
    out: set[int] = set()
    for tid in occ:
        for n in graph.neighbours.get(tid, ()):
            if n not in occ and n in graph.walkable:
                out.add(n)
    return out
