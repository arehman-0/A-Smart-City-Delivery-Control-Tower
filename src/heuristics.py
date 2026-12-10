"""Part B - Heuristics.

OUR HEURISTIC: h_TDM  ("Tunnel-aware Directed-oracle MST with depot term")
---------------------------------------------------------------------------
Let U = undelivered requested stops, D[x][p] = exact cost from cell p to node x
(computed by a reverse UCS on the real directed graph: one-way streets, tunnels,
terrain), and w(a, b) = min(D[b][a], D[a][b]) (symmetrised lower bound).

  R = U ∪ {depot}   if load < |U|          (the van MUST reload at least once)
      U             otherwise
  F = {depot}       if load == 0           (the first node visited must be the depot)
      R             otherwise

  h(s) = min_{x ∈ F} D[x][pos]  +  MST_w(R)

Admissibility.  Any plan from s visits every node of R.  Let x* be the first node of R
it visits:  x* ∈ F, and the cost to reach it is >= D[x*][pos] >= min_{x∈F} D[x][pos].
From x* the rest of the plan visits all of R, so it contains a walk through all nodes of R;
the cheapest such walk costs >= the cheapest Hamiltonian path over R in the metric
closure, which is >= MST_w(R) because a Hamiltonian path IS a spanning tree and
w(a,b) <= true cost between a and b in either direction.  Both terms are lower bounds on
disjoint parts of the plan, so h(s) <= h*(s).  (Infinite D means the node is unreachable,
so h* is infinite too.)

BASELINES
  h_manhattan : c_min * Manhattan to the nearest undelivered stop
                (the textbook baseline - NOT admissible here because a tunnel jump
                 of 20+ cells costs only 4)
  h_farthest  : max over undelivered stops of the tunnel-aware Manhattan lower bound
  h_zero      : 0  (A* = UCS)
INADMISSIBLE VARIANT
  h_sum       : sum of D[u][pos] over undelivered stops (over-counts shared legs)
  (and weighted A* with w > 1 on h_TDM, see search.astar)
"""
from __future__ import annotations

import numpy as np

from src.problem import DeliveryProblem, distances_to

INF = float("inf")


class HeuristicFactory:
    """Pre-computes everything a heuristic needs for one problem (oracles, LB maps, MSTs)."""

    def __init__(self, problem: DeliveryProblem):
        self.p = problem
        w = problem.world
        n = problem.n
        self.N = problem.N
        self.nodes = problem.stop_cells + [problem.depot]          # node N = depot
        radj = problem.reverse_adjacency()
        self.D = [distances_to(problem, t, radj) for t in self.nodes]  # exact oracles
        self.DEPOT_BIT = 1 << self.N
        rr, cc = np.divmod(np.arange(n * n), n)
        cmin = w.c_min
        # plain Manhattan maps (baseline) and tunnel-aware Manhattan lower-bound maps
        self.M = [cmin * (np.abs(rr - r) + np.abs(cc - c)) for r, c in map(w.cell, self.nodes)]
        self.LB = [self._tunnel_lb_map(node, rr, cc, cmin) for node in self.nodes]
        self.D_np = self.D
        # plain Python lists are faster to index than NumPy arrays inside the search loop
        self.D = [d.tolist() for d in self.D]
        self.M = [m.tolist() for m in self.M]
        self.LB = [m.tolist() for m in self.LB]
        self._mst_cache = {}
        self.bits_of = {}
        self.goal = problem.goal_mask
        self.cap_on = True

    def _tunnel_lb_map(self, node, rr, cc, cmin):
        """Lower bound ignoring obstacles/terrain>c_min/one-way, but allowing any number of
        teleports (Floyd-Warshall over the tunnel mouths)."""
        w = self.p.world
        r0, c0 = w.cell(node)
        base = cmin * (np.abs(rr - r0) + np.abs(cc - c0))
        if not w.tunnels or not self.p.use_tunnels:
            return base
        mouths = [m for pair in w.tunnels for m in pair]
        k = len(mouths)
        F = np.full((k, k), INF)
        for i, a in enumerate(mouths):
            for j, b in enumerate(mouths):
                F[i, j] = cmin * (abs(a[0] - b[0]) + abs(a[1] - b[1]))
            F[i, i] = 0.0
            F[i, mouths.index(w.tunnel_exit[a])] = min(F[i, mouths.index(w.tunnel_exit[a])], w.tunnel_cost)
        for m in range(k):
            F = np.minimum(F, F[:, [m]] + F[[m], :])
        # cost(mouth_j -> node)
        to_node = np.array([cmin * (abs(b[0] - r0) + abs(b[1] - c0)) for b in mouths])
        via = np.min(F + to_node[None, :], axis=1)              # mouth_i -> node, via tunnels
        best = base.copy()
        for i, a in enumerate(mouths):
            best = np.minimum(best, cmin * (np.abs(rr - a[0]) + np.abs(cc - a[1])) + via[i])
        return best

    # ------------------------------------------------------------------ MST over node subsets
    def _bits(self, mask):
        b = self.bits_of.get(mask)
        if b is None:
            b = [k for k in range(self.N + 1) if (mask >> k) & 1]
            self.bits_of[mask] = b
        return b

    def mst(self, mask, maps) -> float:
        key = (mask, id(maps))
        v = self._mst_cache.get(key)
        if v is not None:
            return v
        nodes = self._bits(mask)
        if len(nodes) <= 1:
            self._mst_cache[key] = 0.0
            return 0.0
        cells = [self.nodes[k] for k in nodes]

        def wgt(a, b):
            return min(maps[nodes[b]][cells[a]], maps[nodes[a]][cells[b]])
        # Prim's algorithm (written from scratch)
        in_tree = [False] * len(nodes)
        best = [INF] * len(nodes)
        best[0] = 0.0
        total = 0.0
        for _ in range(len(nodes)):
            u = min((i for i in range(len(nodes)) if not in_tree[i]), key=lambda i: best[i])
            if best[u] == INF:
                total = INF
                break
            in_tree[u] = True
            total += best[u]
            for v in range(len(nodes)):
                if not in_tree[v]:
                    wv = wgt(u, v)
                    if wv < best[v]:
                        best[v] = wv
        self._mst_cache[key] = float(total)
        return float(total)

    # ------------------------------------------------------------------ heuristic builders
    def make(self, name: str):
        """Return h(state) for a named heuristic."""
        if name == "zero":
            return lambda s: 0.0
        if name == "manhattan":
            return self._nearest(self.M)
        if name == "manhattan_tunnel":
            return self._nearest(self.LB)
        if name == "farthest":
            return self._farthest(self.LB)
        if name == "tdm":
            return self._tdm(self.D, use_mst=True, use_cap=True)
        if name == "tdm_no_mst":
            return self._tdm(self.D, use_mst=False, use_cap=True)
        if name == "tdm_no_capacity":
            return self._tdm(self.D, use_mst=True, use_cap=False)
        if name == "tdm_no_oracle":            # MST + depot term on the tunnel-aware LB maps
            return self._tdm(self.LB, use_mst=True, use_cap=True)
        if name == "tdm_no_tunnel":            # plain Manhattan maps: NOT admissible here
            return self._tdm(self.M, use_mst=True, use_cap=True)
        if name == "sum":                       # inadmissible variant
            return self._sum(self.D)
        raise ValueError(f"unknown heuristic {name}")

    def _nearest(self, maps):
        goal, N = self.goal, self.N

        def h(s):
            i, mask, _ = s
            U = goal & ~mask
            if not U:
                return 0.0
            return min(maps[k][i] for k in range(N) if (U >> k) & 1)
        return h

    def _farthest(self, maps):
        goal, N = self.goal, self.N

        def h(s):
            i, mask, _ = s
            U = goal & ~mask
            if not U:
                return 0.0
            return max(maps[k][i] for k in range(N) if (U >> k) & 1)
        return h

    def _sum(self, maps):
        goal, N = self.goal, self.N

        def h(s):
            i, mask, _ = s
            U = goal & ~mask
            return float(sum(maps[k][i] for k in range(N) if (U >> k) & 1))
        return h

    def _tdm(self, maps, use_mst=True, use_cap=True):
        goal, N, DB = self.goal, self.N, self.DEPOT_BIT
        bits = self._bits
        mst = self.mst
        popc = [bin(x).count("1") for x in range(1 << N)]

        def h(s):
            i, mask, load = s
            U = goal & ~mask
            if not U:
                return 0.0
            if use_cap and load < popc[U]:
                R = U | DB
                F = DB if load == 0 else R
            else:
                R, F = U, U
            first = min(maps[k][i] for k in bits(F))
            if not use_mst:
                return float(first)
            return float(first + mst(R, maps))
        return h


HEURISTIC_LABELS = {
    "zero": "h=0 (UCS)",
    "manhattan": "Manhattan x c_min (baseline 1)",
    "manhattan_tunnel": "Tunnel-aware Manhattan",
    "farthest": "Farthest stop LB (baseline 2)",
    "tdm": "h_TDM (ours)",
    "tdm_no_mst": "h_TDM - MST term",
    "tdm_no_capacity": "h_TDM - depot/capacity term",
    "tdm_no_oracle": "h_TDM - exact oracle (LB maps)",
    "tdm_no_tunnel": "h_TDM - tunnel awareness",
    "sum": "Sum of oracle distances (inadmissible)",
}
