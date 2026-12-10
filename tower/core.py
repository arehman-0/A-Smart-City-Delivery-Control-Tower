"""Core API reused by every project task:  plan(start, goals)  and  cost(a, b).

Both are thin layers over the OEL code (src/world.py, src/problem.py, src/heuristics.py,
src/search.py) - the OEL planner IS the core of the control tower:

  cost(a, b)          exact cheapest travel cost from cell a to cell b on the real directed
                      graph (terrain, one-way streets, teleport tunnels).  Reverse Dijkstra
                      from b (OEL `distances_to`), cached per target.
  plan(start, goals)  OEL A* with our admissible heuristic h_TDM over an arbitrary set of goal
                      cells; returns the route (cells, actions, cost, visiting order).

Two optional layers turn the same graph into the variants the project needs:
  risk    : a per-cell multiplier m(cell) = 1 + lambda * P(delay | cell, slot)  (Task 3),
            the cost of entering a cell becomes c * m(cell)
  banned  : a set of tunnel ids that may not be used (CSP rule f, tunnel exclusivity)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from config import TWIST_CAPACITY, Settings
from src.heuristics import HeuristicFactory
from src.problem import DeliveryProblem, distances_to
from src.search import astar
from src.world import TELEPORT, World


@dataclass
class Route:
    found: bool
    cells: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    cost: float = float("inf")
    order: list = field(default_factory=list)     # goal indices (0-based) in visiting order
    expanded: int = 0
    tunnels_used: list = field(default_factory=list)


def risk_key(risk):
    """Cache key of a risk layer: its CONTENT (not its id, which Python may reuse)."""
    if risk is None:
        return None
    a = np.ascontiguousarray(risk, dtype=float)
    return hash(a.tobytes())


class City:
    """The OEL world + the core planning API."""

    def __init__(self, inst: dict, grid: np.ndarray, oel_settings: Settings | None = None):
        s = copy.deepcopy(oel_settings) if oel_settings is not None else Settings()
        # the project's fleet capacity replaces the OEL third twist (one van, C = 3)
        s.twists_enabled[TWIST_CAPACITY] = False
        self.world = World(inst, grid, s)
        w = self.world
        self.n = w.n
        self.depot = w.depot
        self.tunnels = list(w.tunnels)                     # [(mouth_a, mouth_b), ...]
        self.mouth_tunnel = {}
        for k, (a, b) in enumerate(self.tunnels):
            self.mouth_tunnel[a] = k
            self.mouth_tunnel[b] = k
        self._adj_cache = {}
        self._radj_cache = {}
        self._dist_cache = {}
        self.free_cells = [tuple(map(int, x)) for x in np.argwhere(w.free)]

    # ------------------------------------------------------------------ graph variants
    def adjacency(self, risk=None, banned=()):
        """Adjacency list for a (risk layer, banned tunnels) variant. Cached."""
        key = (risk_key(risk), tuple(sorted(banned)))
        adj = self._adj_cache.get(key)
        if adj is not None:
            return adj
        w = self.world
        ban_mouths = {m for k in banned for m in self.tunnels[k]}
        ban_idx = {w.idx(m) for m in ban_mouths}
        mult = None if risk is None else np.asarray(risk, dtype=float).ravel().tolist()
        adj = []
        for i, lst in enumerate(w.adj):
            out = []
            for j, c, a in lst:
                if a == TELEPORT:
                    if i in ban_idx:
                        continue
                    out.append((j, c, a))
                else:
                    out.append((j, c * mult[j] if mult is not None else c, a))
            adj.append(out)
        self._adj_cache[key] = adj
        if len(self._adj_cache) > 64:                     # keep memory bounded
            self._adj_cache.pop(next(iter(self._adj_cache)))
        return adj

    def _variant_world(self, risk=None, banned=()):
        if risk is None and not banned:
            return self.world
        w = copy.copy(self.world)
        w.adj = self.adjacency(risk, banned)
        if banned:
            ban = {m for k in banned for m in self.tunnels[k]}
            w.tunnel_exit = {a: b for a, b in self.world.tunnel_exit.items() if a not in ban}
        return w

    # ------------------------------------------------------------------ cost(a, b)
    def dist_to(self, target, risk=None, banned=()):
        """Array over all cells: exact cost from every cell to `target` (cached)."""
        key = (tuple(target), risk_key(risk), tuple(sorted(banned)))
        d = self._dist_cache.get(key)
        if d is not None:
            return d
        rkey = (risk_key(risk), tuple(sorted(banned)))
        radj = self._radj_cache.get(rkey)
        if radj is None:
            adj = self.adjacency(risk, banned)
            radj = [[] for _ in range(self.n * self.n)]
            for i, lst in enumerate(adj):
                for j, c, _a in lst:
                    radj[j].append((i, c))
            self._radj_cache[rkey] = radj

        class _P:                                       # minimal problem for distances_to
            n = self.n
        d = distances_to(_P, self.world.idx(tuple(target)), radj)
        self._dist_cache[key] = d
        if len(self._dist_cache) > 4096:
            self._dist_cache.pop(next(iter(self._dist_cache)))
        return d

    def dist_from(self, source, risk=None, banned=()):
        """Array over all cells: exact cost from `source` to every cell (forward Dijkstra,
        written from scratch like the OEL reverse UCS).  Cached."""
        key = ("from", tuple(source), risk_key(risk), tuple(sorted(banned)))
        d = self._dist_cache.get(key)
        if d is not None:
            return d
        import heapq
        adj = self.adjacency(risk, banned)
        dist = np.full(self.n * self.n, np.inf)
        s = self.world.idx(tuple(source))
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u]:
                continue
            for v, c, _a in adj[u]:
                nd = du + c
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        self._dist_cache[key] = dist
        return dist

    def cost(self, a, b, risk=None, banned=()) -> float:
        """Travel cost from cell a to cell b (the project API)."""
        if tuple(a) == tuple(b):
            return 0.0
        return float(self.dist_to(b, risk, banned)[self.world.idx(tuple(a))])

    # ------------------------------------------------------------------ plan(start, goals)
    def plan(self, start, goals, risk=None, banned=(), first=(), use_tunnels=True) -> Route:
        """Cheapest route from `start` visiting every cell in `goals` (any order unless
        `first` fixes a prefix of goal indices).  OEL A* + h_TDM on the chosen graph variant."""
        goals = [tuple(g) for g in goals]
        if not goals:
            return Route(True, [tuple(start)], [], 0.0, [])
        w = self._variant_world(risk, banned)
        wv = copy.copy(w)
        wv.stops = goals
        wv.capacity = len(goals)
        prob = DeliveryProblem(wv, start_cell=tuple(start), order_first=list(first),
                               use_tunnels=use_tunnels)
        hf = HeuristicFactory(prob)
        res = astar(prob, hf.make("tdm"))
        if not res.found:
            return Route(False, expanded=res.expanded)
        cells = prob.path_cells(res.states)
        order = [k - 1 for k in prob.delivery_order(res.states)]
        used = []
        for c, a in zip(cells[:-1], res.actions):
            if a == TELEPORT:
                used.append(self.mouth_tunnel[c])
        return Route(True, cells, list(res.actions), float(res.cost), order, res.expanded, used)

    def trip(self, goals, risk=None, banned=(), start=None, end=None) -> Route:
        """Depot -> goals -> depot (a vehicle trip in one slot)."""
        start = tuple(start) if start is not None else self.depot
        end = tuple(end) if end is not None else self.depot
        out = self.plan(start, goals, risk, banned)
        if not out.found:
            return out
        back = self.plan(out.cells[-1], [end], risk, banned)
        if not back.found:
            return Route(False)
        return Route(True, out.cells + back.cells[1:], out.actions + back.actions,
                     out.cost + back.cost, out.order, out.expanded + back.expanded,
                     out.tunnels_used + back.tunnels_used)

    def path_cost(self, cells, risk=None) -> float:
        """Cost of driving an explicit cell sequence (teleports included)."""
        w = self.world
        mult = None if risk is None else np.asarray(risk).ravel()
        tot = 0.0
        for a, b in zip(cells[:-1], cells[1:]):
            if w.tunnel_exit.get(a) == b and abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1:
                tot += w.tunnel_cost
            else:
                c = float(w.cost_map[b])
                tot += c * (mult[w.idx(b)] if mult is not None else 1.0)
        return tot


def build_city(project) -> City:
    return City(project.inst, project.grid, project.settings.oel)
