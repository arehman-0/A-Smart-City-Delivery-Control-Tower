"""Part A - World model.

The city is a NumPy grid (values 0..3 = road, grass, mud, ford; -1 = blocked).
On top of the instance we build our twists:

* teleport_tunnels (assigned): K pairs of tunnel mouths.  At a mouth the agent may
  take the TELEPORT action and appear at the paired mouth for a fixed cost.
  -> changes the TRANSITION MODEL (non-local edges) and the COST FUNCTION.
* one_way_streets (assigned): street segments that may only be driven in one direction.
  A move is illegal if it leaves or enters a one-way cell against its arrow
  (turning on/off the street sideways is allowed).
  -> changes the TRANSITION MODEL (the graph becomes directed).
* van_capacity (our own twist): the van carries at most C parcels and must return to the
  depot to reload.  -> changes the STATE SPACE (adds `load`) and the GOAL TEST.

Twist placement is generated deterministically from the instance hash, so the instructor
can regenerate it from the CMS IDs alone.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from config import TWIST_CAPACITY, TWIST_ONEWAY, TWIST_TUNNELS, Settings

TERRAINS = ["road", "grass", "mud", "ford"]
# direction index: 0=N, 1=S, 2=E, 3=W ; 4 = TELEPORT
DIRS = [(-1, 0), (1, 0), (0, 1), (0, -1)]
DIR_NAMES = ["N", "S", "E", "W", "T"]
OPP = [1, 0, 3, 2]
PERP = [(2, 3), (2, 3), (0, 1), (0, 1)]
TELEPORT = 4


# --------------------------------------------------------------------------- cost map
def cost_map_vectorised(grid: np.ndarray, cost_lut: np.ndarray) -> np.ndarray:
    """Vectorised: one fancy-indexing lookup + one np.where.  O(n^2) in C."""
    return np.where(grid >= 0, cost_lut[np.clip(grid, 0, None)], np.inf)


def cost_map_loop(grid_list: list, cost_lut: list) -> list:
    """Pure-Python reference implementation used for the speed-up benchmark."""
    n = len(grid_list)
    out = [[0.0] * len(grid_list[0]) for _ in range(n)]
    for r in range(n):
        row, orow = grid_list[r], out[r]
        for c in range(len(row)):
            v = row[c]
            orow[c] = float("inf") if v < 0 else float(cost_lut[v])
    return out


def legal_move_masks_vectorised(free: np.ndarray, oneway: np.ndarray) -> np.ndarray:
    """legal[d, r, c] = True if moving in direction d from (r, c) is allowed.

    Built with array shifts only (no Python loop over cells)."""
    n, m = free.shape
    fp = np.pad(free, 1, constant_values=False)       # outside the grid = blocked
    op = np.pad(oneway, 1, constant_values=-1)
    legal = np.empty((4, n, m), dtype=bool)
    for d, (dr, dc) in enumerate(DIRS):
        # dst_*[r, c] describes the destination cell (r+dr, c+dc)
        dst_free = fp[1 + dr:1 + dr + n, 1 + dc:1 + dc + m]
        dst_ow = op[1 + dr:1 + dr + n, 1 + dc:1 + dc + m]
        legal[d] = free & dst_free & (oneway != OPP[d]) & (dst_ow != OPP[d])
    return legal


def legal_move_masks_loop(free: np.ndarray, oneway: np.ndarray) -> np.ndarray:
    n, m = free.shape
    legal = np.zeros((4, n, m), dtype=bool)
    for r in range(n):
        for c in range(m):
            if not free[r, c]:
                continue
            for d, (dr, dc) in enumerate(DIRS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < m and free[nr, nc] \
                        and oneway[r, c] != OPP[d] and oneway[nr, nc] != OPP[d]:
                    legal[d, r, c] = True
    return legal


# --------------------------------------------------------------------------- world
class World:
    def __init__(self, inst: dict, grid: np.ndarray, settings: Settings | None = None):
        self.settings = settings or Settings()
        s = self.settings
        self.inst = dict(inst)
        self.grid = np.asarray(grid, dtype=np.int64)
        self.n = int(self.grid.shape[0])
        self.terrain_cost = dict(inst["terrain_cost"])
        self.cost_lut = np.array([self.terrain_cost[t] for t in TERRAINS], dtype=float)
        self.cost_map = cost_map_vectorised(self.grid, self.cost_lut)
        self.free = self.grid >= 0
        self.c_min = float(self.cost_lut.min())
        self.seed = int(inst["instance_id"], 16)

        # ---- start / stops with live overrides
        self.start = tuple(s.start) if s.start else tuple(inst["start"])
        stops = [tuple(x) for x in inst["delivery_stops"]]
        for sid, cell in s.stop_overrides.items():
            if not 1 <= sid <= len(stops):
                raise ValueError(f"stop id {sid} out of range 1..{len(stops)}")
            stops[sid - 1] = tuple(cell)
        self.stops = stops
        for cell in [self.start, *self.stops]:
            if not self.in_bounds(cell) or not self.free[cell]:
                raise ValueError(f"cell {cell} is blocked or outside the grid")
        self.depot = self.start
        self.slip = float(s.slip_probability if s.slip_probability is not None
                          else inst["slip_probability"])
        self.rival_depth = int(s.rival_depth if s.rival_depth is not None
                               else inst["adversary_search_depth"])
        self.adversary = inst["adversary"]

        # ---- twists
        self.tw_tunnels = s.twists_enabled.get(TWIST_TUNNELS, True)
        self.tw_oneway = s.twists_enabled.get(TWIST_ONEWAY, True)
        self.tw_capacity = s.twists_enabled.get(TWIST_CAPACITY, True)
        self.capacity = s.capacity if self.tw_capacity else len(self.stops)
        self.tunnel_cost = float(s.tunnel_cost)
        # placement is always generated (so toggling a twist does not move the other one)
        self.tunnels, self.oneway, self.oneway_segments = self._generate_twists()
        if not self.tw_tunnels:
            self.tunnels = []
        if not self.tw_oneway:
            self.oneway = np.full_like(self.oneway, -1)
            self.oneway_segments = []
        self.tunnel_exit = {}
        for a, b in self.tunnels:
            self.tunnel_exit[a] = b
            self.tunnel_exit[b] = a
        self.legal = legal_move_masks_vectorised(self.free, self.oneway)
        self._build_adjacency()
        if not self.solvable():
            raise ValueError("instance not solvable with these overrides "
                             "(a stop or the depot is unreachable in the directed graph)")

    # ------------------------------------------------------------------ helpers
    def in_bounds(self, cell) -> bool:
        return 0 <= cell[0] < self.n and 0 <= cell[1] < self.n

    def idx(self, cell) -> int:
        return cell[0] * self.n + cell[1]

    def cell(self, i: int) -> tuple:
        return divmod(i, self.n)

    def terrain_of(self, cell) -> str:
        v = int(self.grid[cell])
        return "blocked" if v < 0 else TERRAINS[v]

    # ------------------------------------------------------------------ twist generation
    def _generate_twists(self):
        rng = np.random.default_rng(self.seed ^ 0x7A11)
        s = self.settings
        n = self.n
        reserved = {tuple(self.inst["start"]), *[tuple(x) for x in self.inst["delivery_stops"]]}
        free_cells = [tuple(map(int, x)) for x in np.argwhere(self.free)]
        for _attempt in range(200):
            # --- tunnels: pairs of distant road/grass cells
            cand = [c for c in free_cells if c not in reserved and self.grid[c] <= 1]
            tunnels, used = [], set()
            tries = 0
            while len(tunnels) < s.n_tunnels and tries < 5000:
                tries += 1
                a = cand[int(rng.integers(len(cand)))]
                b = cand[int(rng.integers(len(cand)))]
                if a in used or b in used or a == b:
                    continue
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) < n // 2:
                    continue
                tunnels.append((a, b)); used |= {a, b}
            # --- one-way street segments along rows / columns
            oneway = np.full((n, n), -1, dtype=np.int64)
            segments = []
            tries = 0
            while len(segments) < s.n_oneway_segments and tries < 5000:
                tries += 1
                horizontal = bool(rng.integers(2))
                line = int(rng.integers(n))
                cells = [(line, k) if horizontal else (k, line) for k in range(n)]
                runs, cur = [], []
                for c in cells:
                    if self.free[c] and oneway[c] < 0 and c not in used:
                        cur.append(c)
                    else:
                        if len(cur) >= 5: runs.append(cur)
                        cur = []
                if len(cur) >= 5: runs.append(cur)
                if not runs:
                    continue
                run = runs[int(rng.integers(len(runs)))]
                length = int(rng.integers(5, min(12, len(run)) + 1))
                off = int(rng.integers(0, len(run) - length + 1))
                seg = run[off:off + length]
                d = (2 if rng.integers(2) else 3) if horizontal else (0 if rng.integers(2) else 1)
                for c in seg:
                    oneway[c] = d
                segments.append({"cells": seg, "dir": DIR_NAMES[d]})
            # --- directed solvability check (depot <-> every stop)
            legal = legal_move_masks_vectorised(self.free, oneway)
            if self._strongly_ok(legal, tunnels, oneway):
                return tunnels, oneway, segments
        raise RuntimeError("could not place solvable twists")

    def _strongly_ok(self, legal, tunnels, oneway) -> bool:
        targets = [tuple(self.inst["start"]), *[tuple(x) for x in self.inst["delivery_stops"]]]
        ex = {}
        for a, b in tunnels:
            ex[a] = b; ex[b] = a
        fwd = self._reach(targets[0], legal, ex, reverse=False)
        bwd = self._reach(targets[0], legal, ex, reverse=True)
        return all(t in fwd and t in bwd for t in targets)

    def _reach(self, src, legal, ex, reverse=False):
        n = self.n
        seen = {src}; q = deque([src])
        while q:
            r, c = q.popleft()
            nbrs = []
            for d, (dr, dc) in enumerate(DIRS):
                if not reverse:
                    if legal[d, r, c]:
                        nbrs.append((r + dr, c + dc))
                else:  # predecessors: cell p with legal[d, p] and p + dir = (r, c)
                    pr, pc = r - dr, c - dc
                    if 0 <= pr < n and 0 <= pc < n and legal[d, pr, pc]:
                        nbrs.append((pr, pc))
            if (r, c) in ex:
                nbrs.append(ex[(r, c)])
            for nb in nbrs:
                if nb not in seen:
                    seen.add(nb); q.append(nb)
        return seen

    def solvable(self) -> bool:
        targets = [self.start, *self.stops]
        fwd = self._reach(self.start, self.legal, self.tunnel_exit)
        bwd = self._reach(self.start, self.legal, self.tunnel_exit, reverse=True)
        return all(t in fwd and t in bwd for t in targets)

    # ------------------------------------------------------------------ graph
    def _build_adjacency(self):
        """adj[i] = list of (j, cost, action).  Cost = terrain cost of the cell entered,
        or tunnel_cost for a teleport."""
        n = self.n
        self.adj = [[] for _ in range(n * n)]
        cm = self.cost_map
        for d, (dr, dc) in enumerate(DIRS):
            rs, cs = np.nonzero(self.legal[d])
            for r, c in zip(rs.tolist(), cs.tolist()):
                nr, nc = r + dr, c + dc
                self.adj[r * n + c].append((nr * n + nc, float(cm[nr, nc]), d))
        for a, b in self.tunnel_exit.items():
            self.adj[self.idx(a)].append((self.idx(b), self.tunnel_cost, TELEPORT))

    def neighbors(self, cell, allow_tunnels=True):
        """[(next_cell, cost, action)] for a cell (used by the game and the UI)."""
        out = []
        for j, cost, a in self.adj[self.idx(cell)]:
            if a == TELEPORT and not allow_tunnels:
                continue
            out.append((self.cell(j), cost, a))
        return out

    def move_target(self, cell, action):
        """Deterministic result of an action (None if illegal)."""
        r, c = cell
        if action == TELEPORT:
            return self.tunnel_exit.get(cell)
        if not self.legal[action, r, c]:
            return None
        dr, dc = DIRS[action]
        return (r + dr, c + dc)

    # ------------------------------------------------------------------ stochastic simulator
    def step(self, cell, action, rng: np.random.Generator):
        """Execute an action in the real (stochastic) world.

        With probability `slip` a move slips to one of the two perpendicular directions.
        If the slipped move is illegal the van stays put (wasted time = cost of its cell).
        Teleports never slip.  Returns (new_cell, cost, slipped)."""
        if action != TELEPORT and rng.random() < self.slip:
            act = PERP[action][int(rng.integers(2))]
            tgt = self.move_target(cell, act)
            if tgt is None:
                return cell, float(self.cost_map[cell]), True
            return tgt, float(self.cost_map[tgt]), True
        tgt = self.move_target(cell, action)
        if tgt is None:
            return cell, float(self.cost_map[cell]), False
        cost = self.tunnel_cost if action == TELEPORT else float(self.cost_map[tgt])
        return tgt, cost, False

    # ------------------------------------------------------------------ summary
    def describe(self) -> dict:
        return {
            "instance_id": self.inst["instance_id"], "grid_size": self.n,
            "terrain_cost": self.terrain_cost, "start_depot": self.start,
            "stops": {i + 1: s for i, s in enumerate(self.stops)},
            "adversary": self.adversary, "rival_depth": self.rival_depth,
            "slip_probability": self.slip, "capacity": self.capacity,
            "twists": {"teleport_tunnels": self.tw_tunnels, "one_way_streets": self.tw_oneway,
                       "van_capacity (ours)": self.tw_capacity},
            "tunnels": [(a, b) for a, b in self.tunnels], "tunnel_cost": self.tunnel_cost,
            "n_oneway_cells": int((self.oneway >= 0).sum()),
            "free_cells": int(self.free.sum()),
        }


def build_world(settings: Settings | None = None) -> World:
    from config import load_instance
    inst, grid = load_instance()
    return World(inst, grid, settings)


def benchmark_cost_map(world: World, repeats: int = 30, scales=(1, 2, 4, 8)) -> list:
    """Vectorised vs pure-Python loop for the cost map and the legal-move masks.
    Larger grids are made by tiling our instance (same terrain distribution)."""
    rows = []
    for k in scales:
        g = np.tile(world.grid, (k, k))
        ow = np.tile(world.oneway, (k, k))
        free = g >= 0
        gl, lut = g.tolist(), world.cost_lut.tolist()
        reps = max(3, repeats // k)

        def timeit(fn):
            best = []
            for _ in range(reps):
                t0 = time.perf_counter(); fn(); best.append(time.perf_counter() - t0)
            return float(np.median(best))
        t_vec = timeit(lambda: cost_map_vectorised(g, world.cost_lut))
        t_loop = timeit(lambda: cost_map_loop(gl, lut))
        # correctness check
        assert np.array_equal(np.array(cost_map_loop(gl, lut)), cost_map_vectorised(g, world.cost_lut))
        reps2 = max(2, reps // 3)
        tv2 = []; tl2 = []
        for _ in range(reps2):
            t0 = time.perf_counter(); a = legal_move_masks_vectorised(free, ow); tv2.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); b = legal_move_masks_loop(free, ow); tl2.append(time.perf_counter() - t0)
        assert np.array_equal(a, b)
        rows.append({"grid": f"{g.shape[0]}x{g.shape[1]}", "cells": int(g.size),
                     "costmap_loop_ms": t_loop * 1e3, "costmap_vec_ms": t_vec * 1e3,
                     "costmap_speedup": t_loop / t_vec,
                     "legal_loop_ms": float(np.median(tl2)) * 1e3,
                     "legal_vec_ms": float(np.median(tv2)) * 1e3,
                     "legal_speedup": float(np.median(tl2) / np.median(tv2))})
    return rows
