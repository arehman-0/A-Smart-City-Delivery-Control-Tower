"""Part B - The delivery task as ONE search problem.

State  s = (cell, delivered_mask, load)
  cell            : flat index r*n + c of the van
  delivered_mask  : bit k set <=> stop k (0-based) already delivered
  load            : parcels currently in the van  (our third twist: van capacity)

Actions : N, S, E, W (legal only if not blocked and not against a one-way arrow)
          TELEPORT  (only on a tunnel mouth -> paired mouth, fixed cost)
Effects : entering a stop with load > 0 delivers it (if the constraints allow it);
          entering the depot reloads the van to min(C, parcels still undelivered).
Cost    : terrain cost of the cell entered (road 3, grass 5, mud 7, ford 9) or tunnel cost.
Goal    : every requested stop delivered.

Optional dispatcher constraints (used by the LLM tools in Part D): a subset of stops,
"deliver these first, in this order", "deliver this one last", banned terrains,
banned cells, and no tunnels.
"""
from __future__ import annotations

import heapq

import numpy as np

from src.world import TELEPORT, TERRAINS, World


def popcount(x: int) -> int:
    return bin(x).count("1")


class DeliveryProblem:
    def __init__(self, world: World, start_cell=None, delivered=(), load=None, subset=None,
                 order_first=(), last=None, avoid_terrain=(), use_tunnels=True,
                 avoid_cells=()):
        self.world = world
        self.n = world.n
        self.N = len(world.stops)
        self.stop_cells = [world.idx(s) for s in world.stops]
        self.depot = world.idx(world.depot)
        self.capacity = world.capacity
        subset = list(range(self.N)) if subset is None else list(subset)
        self.goal_mask = 0
        for k in subset:
            self.goal_mask |= 1 << k
        self.order_first = list(order_first)
        self.last = last
        self.avoid_terrain = tuple(avoid_terrain)
        self.use_tunnels = use_tunnels
        self.avoid_cells = {world.idx(tuple(c)) for c in avoid_cells}

        # ---- filtered adjacency (dispatcher constraints change the graph)
        banned_t = {TERRAINS.index(t) for t in self.avoid_terrain}
        g = world.grid.ravel()
        must_keep = set(self.stop_cells) | {self.depot}
        if start_cell is not None:
            must_keep.add(world.idx(tuple(start_cell)))

        def ok(j):
            if j in must_keep:
                return True
            return int(g[j]) not in banned_t and j not in self.avoid_cells
        self.adj = [[(j, c, a) for (j, c, a) in world.adj[i]
                     if ok(j) and (use_tunnels or a != TELEPORT)]
                    for i in range(self.n * self.n)]

        # ---- stops per cell (two stops may share a cell after a live override)
        self.stops_at = {}
        for k, ci in enumerate(self.stop_cells):
            self.stops_at.setdefault(ci, []).append(k)

        # ---- delivery permission table  allowed[k][mask]
        full = 1 << self.N
        self.allowed = [[self._can_deliver(k, m) for m in range(full)] for k in range(self.N)]

        start = world.idx(tuple(start_cell)) if start_cell is not None else self.depot
        dmask = 0
        for k in delivered:
            dmask |= 1 << k
        remaining = popcount(self.goal_mask & ~dmask)
        if load is None:
            load = min(self.capacity, remaining)
        self.initial = (start, dmask, int(load))

    # ------------------------------------------------------------------ constraints
    def _can_deliver(self, k, mask) -> bool:
        if not (self.goal_mask >> k) & 1 or (mask >> k) & 1:
            return False
        if k in self.order_first:
            pos = self.order_first.index(k)
            for p in self.order_first[:pos]:
                if not (mask >> p) & 1:
                    return False
        else:
            for p in self.order_first:
                if not (mask >> p) & 1:
                    return False
        if self.last is not None and k == self.last:
            if (mask | (1 << k)) & self.goal_mask != self.goal_mask:
                return False
        return True

    # ------------------------------------------------------------------ search interface
    def is_goal(self, s) -> bool:
        return s[1] & self.goal_mask == self.goal_mask

    def successors(self, s):
        i, mask, load = s
        out = []
        for j, c, a in self.adj[i]:
            nmask, nload = mask, load
            ks = self.stops_at.get(j)
            if ks is not None and nload > 0:
                for k in ks:
                    if nload > 0 and self.allowed[k][nmask]:
                        nmask |= 1 << k
                        nload -= 1
            if j == self.depot:
                nload = min(self.capacity, popcount(self.goal_mask & ~nmask))
            out.append((a, (j, nmask, nload), c))
        return out

    # ------------------------------------------------------------------ helpers
    def path_cells(self, states):
        return [self.world.cell(s[0]) for s in states]

    def delivery_order(self, states):
        order, prev = [], states[0][1]
        for s in states[1:]:
            new = s[1] & ~prev
            for k in range(self.N):
                if (new >> k) & 1:
                    order.append(k + 1)
            prev = s[1]
        return order

    def reverse_adjacency(self):
        radj = [[] for _ in range(self.n * self.n)]
        for i, lst in enumerate(self.adj):
            for j, c, _a in lst:
                radj[j].append((i, c))
        return radj


def distances_to(problem: DeliveryProblem, target_idx: int, radj=None) -> np.ndarray:
    """Exact cost from EVERY cell to `target` = UCS (Dijkstra) on the reversed directed
    graph.  Written from scratch; respects one-way streets, tunnels and banned terrain."""
    radj = radj if radj is not None else problem.reverse_adjacency()
    dist = np.full(problem.n * problem.n, np.inf)
    dist[target_idx] = 0.0
    pq = [(0.0, target_idx)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, c in radj[u]:
            nd = d + c
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
