"""Task 1 - Rival agent: adversarial search on a reduced 7 x 7 board (written from scratch).

GAME (rebuilt at every decision, centred on the midpoint of van and chaser):
  state      s = (van cell, chaser cell, battery, k)     k = index of the next stop of the trip
  players    MAX = our van, MIN = the chaser (instance: type "chaser", search depth 3)
  MAX moves  N/S/E/W (one-way aware, inside the window), TELEPORT (leaves the window), WAIT
  MIN moves  N/S/E/W inside the window, WAIT (no tunnels, may not enter the depot)
  effects    entering the next stop delivers it (k += 1); every move drains the battery by its
             cost (WAIT drains 1)
  terminal   capture (same cell, or the two swap cells)  -> -BIG
             all stops of the trip delivered               -> +BIG
             battery exhausted away from the depot          -> -BIG / 2
  leaves     our evaluation function E(s) (6 features, below)

Minimax and Alpha-Beta search every ply deterministically; the SLIP (p = 0.16) is applied
only by the simulator, after which the van replans its route with the OEL planner.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.world import PERP, TELEPORT

BIG = 10_000.0
WAIT = 5


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# =============================================================================== evaluation
@dataclass
class Weights:
    progress: float = 1.0      # f1 -(exact cost to the next stop) / c_min
    safety: float = 2.0        # f2 min(Manhattan(van, chaser), 6)
    battery: float = 0.5       # f3 (battery - exact cost back to the depot) / 100, clipped
    delivered: float = 8.0     # f4 parcels delivered so far in this line of play
    mobility: float = 0.5      # f5 #exits(van) - 0.5 #exits(chaser)
    tunnel: float = 0.5        # f6 tunnel-escape margin (chaser minus van distance to a mouth)
    danger: float = 6.0        # f7 slip danger: -1 if the chaser is within 2 (one slip from capture)

    def vec(self):
        return (self.progress, self.safety, self.battery, self.delivered, self.mobility,
                self.tunnel, self.danger)


FEATURES = ["progress", "safety", "battery", "delivered", "mobility", "tunnel", "danger"]


class VanEval:
    """E(s) = sum_i w_i f_i(s), from the van's point of view."""

    def __init__(self, city, weights: Weights, safety_cap=6):
        self.city = city
        w = city.world
        self.w = w
        self.weights = weights
        self.cap = safety_cap
        self.mouths = [m for pair in w.tunnels for m in pair]
        n = w.n
        self.exits = [[len(w.neighbors((r, c), allow_tunnels=False)) for c in range(n)]
                      for r in range(n)]
        self.to_depot = city.dist_to(city.depot).tolist()
        self.target_maps = []           # per decision: [dist map to stop k, ...]
        self.targets = []

    def set_targets(self, targets):
        self.targets = list(targets)
        self.target_maps = [self.city.dist_to(t).tolist() for t in self.targets]

    def features(self, a, r, bat, k):
        w = self.w
        i = a[0] * w.n + a[1]
        if k < len(self.target_maps):
            prog = -self.target_maps[k][i] / w.c_min
        else:
            prog = 0.0
        safety = min(manhattan(a, r), self.cap)
        margin = max(-5.0, min(5.0, (bat - self.to_depot[i]) / 100.0))
        mob = self.exits[a[0]][a[1]] - 0.5 * self.exits[r[0]][r[1]]
        if self.mouths:
            m = min(self.mouths, key=lambda x: manhattan(a, x))
            tun = max(-5, min(5, manhattan(r, m) - manhattan(a, m)))
        else:
            tun = 0.0
        # f7: Minimax/Alpha-Beta assume moves never slip; this feature puts the slip back
        # into the evaluation: at distance <= 2 a single slip (p = 0.16) lets the chaser in
        danger = -1.0 if manhattan(a, r) <= 2 else 0.0
        return (prog, safety, margin, float(k), mob, tun, danger)

    def __call__(self, a, r, bat, k):
        return sum(x * y for x, y in zip(self.features(a, r, bat, k), self.weights.vec()))


class ChaserEval:
    """The rival's own evaluation (van's point of view: bigger = safer for the van)."""

    def __call__(self, a, r, bat, k):
        return float(manhattan(a, r))


# =============================================================================== search
class RivalGame:
    def __init__(self, city, evaluator, window=7, ordering=True, blocked=()):
        self.city = city
        self.w = city.world
        self.eval = evaluator
        self.half = window // 2
        self.ordering = ordering
        self.nodes = 0
        self.center = None
        self.targets = []
        self.blocked = set(blocked)           # e.g. other chasers of a swarm

    # ---- moves on the reduced board
    def _inside(self, c):
        return abs(c[0] - self.center[0]) <= self.half and abs(c[1] - self.center[1]) <= self.half

    def van_moves(self, a, r, bat):
        mv = [(WAIT, a, 1.0)]
        for nxt, cost, act in self.w.neighbors(a, allow_tunnels=True):
            if nxt in self.blocked:
                continue
            if act == TELEPORT or self._inside(nxt):
                mv.append((act, nxt, cost))
        if self.ordering:
            # OUR move ordering: deliver now > tunnel escape when threatened > closer to the
            # next stop (exact oracle) > further from the chaser
            maps = getattr(self.eval, "target_maps", None)
            n = self.w.n

            def key(m):
                act, c, _ = m
                if self.targets and c == self.targets[0]:
                    return (-2, 0, 0)
                if act == TELEPORT and manhattan(a, r) <= 3:
                    return (-1, 0, 0)
                d = maps[0][c[0] * n + c[1]] if maps else 0
                return (0, d, -manhattan(c, r))
            mv.sort(key=key)
        return mv

    def chaser_moves(self, a, r):
        mv = [(WAIT, r)]
        for nxt, _c, act in self.w.neighbors(r, allow_tunnels=False):
            if nxt == self.w.depot:               # the depot is a safe zone
                continue
            if self._inside(nxt):
                mv.append((act, nxt))
        if self.ordering:
            mv.sort(key=lambda m: manhattan(m[1], a))   # most threatening first
        return mv

    # ---- transitions / terminals
    def _advance(self, na, bat, cost, k):
        bat = bat - cost
        if k < len(self.targets) and na == self.targets[k]:
            k += 1
        return bat, k

    def _terminal(self, a, r, bat, k, prev_a=None, prev_r=None):
        if a == r or (prev_a is not None and prev_a == r and prev_r == a):
            return -BIG
        if k >= len(self.targets) and self.targets:
            return BIG
        if bat <= 0 and a != self.w.depot:
            return -BIG / 2
        return None

    @staticmethod
    def _tv(t, ply):
        return t - ply if t > 0 else t + ply       # quick wins, slow losses

    # ---- Minimax
    def minimax(self, a, r, bat, k, depth, max_turn, ply=0):
        self.nodes += 1
        if depth == 0 or not self._inside(a):
            return self.eval(a, r, bat, k)
        if max_turn:
            best = -float("inf")
            for _act, na, cost in self.van_moves(a, r, bat):
                nb, nk = self._advance(na, bat, cost, k)
                t = self._terminal(na, r, nb, nk)
                v = self._tv(t, ply) if t is not None else \
                    self.minimax(na, r, nb, nk, depth - 1, False, ply + 1)
                best = max(best, v)
            return best
        best = float("inf")
        for _act, nr in self.chaser_moves(a, r):
            t = self._terminal(a, nr, bat, k)
            v = self._tv(t, ply) if t is not None else \
                self.minimax(a, nr, bat, k, depth - 1, True, ply + 1)
            best = min(best, v)
        return best

    # ---- Alpha-Beta
    def alphabeta(self, a, r, bat, k, depth, alpha, beta, max_turn, ply=0):
        self.nodes += 1
        if depth == 0 or not self._inside(a):
            return self.eval(a, r, bat, k)
        if max_turn:
            v = -float("inf")
            for _act, na, cost in self.van_moves(a, r, bat):
                nb, nk = self._advance(na, bat, cost, k)
                t = self._terminal(na, r, nb, nk)
                child = self._tv(t, ply) if t is not None else \
                    self.alphabeta(na, r, nb, nk, depth - 1, alpha, beta, False, ply + 1)
                v = max(v, child)
                alpha = max(alpha, v)
                if alpha >= beta:
                    break                                   # beta cut-off
            return v
        v = float("inf")
        for _act, nr in self.chaser_moves(a, r):
            t = self._terminal(a, nr, bat, k)
            child = self._tv(t, ply) if t is not None else \
                self.alphabeta(a, nr, bat, k, depth - 1, alpha, beta, True, ply + 1)
            v = min(v, child)
            beta = min(beta, v)
            if alpha >= beta:
                break                                       # alpha cut-off
        return v

    # ---- root decisions
    def window_center(self, a, r):
        """The 7 x 7 board is centred on the midpoint of van and chaser, so that both
        players are on the board whenever the van is engaged (distance <= 5)."""
        if r is None or manhattan(a, r) > 2 * self.half:
            return a
        return ((a[0] + r[0]) // 2, (a[1] + r[1]) // 2)

    def decide_van(self, a, r, bat, targets, depth, algorithm="alphabeta"):
        self.center, self.targets, self.nodes = self.window_center(a, r), list(targets), 0
        best_act, best_v = WAIT, -float("inf")
        alpha, beta = -float("inf"), float("inf")
        for act, na, cost in self.van_moves(a, r, bat):
            nb, nk = self._advance(na, bat, cost, 0)
            t = self._terminal(na, r, nb, nk)
            if t is not None:
                v = t
                self.nodes += 1
            elif algorithm == "minimax":
                v = self.minimax(na, r, nb, nk, depth - 1, False, 1)
            else:
                v = self.alphabeta(na, r, nb, nk, depth - 1, alpha, beta, False, 1)
            if v > best_v:
                best_act, best_v = act, v
            alpha = max(alpha, best_v)
        return best_act, best_v, self.nodes

    def decide_chaser(self, a, r, bat, targets, depth, algorithm="alphabeta"):
        self.center, self.targets, self.nodes = r, list(targets), 0
        best_act, best_v = WAIT, float("inf")
        alpha, beta = -float("inf"), float("inf")
        for act, nr in self.chaser_moves(a, r):
            t = self._terminal(a, nr, bat, 0)
            if t is not None:
                v = t
                self.nodes += 1
            elif algorithm == "minimax":
                v = self.minimax(a, nr, bat, 0, depth - 1, True, 1)
            else:
                v = self.alphabeta(a, nr, bat, 0, depth - 1, alpha, beta, True, 1)
            if v < best_v:
                best_act, best_v = act, v
            beta = min(beta, best_v)
        return best_act, best_v, self.nodes


def apply(world, cell, act):
    if act == WAIT:
        return cell
    return world.move_target(cell, act)


# =============================================================================== episodes
@dataclass
class GameResult:
    outcome: str = "draw"          # win | loss | draw
    reason: str = ""
    cost: float = 0.0
    steps: int = 0
    delivered: int = 0
    n_targets: int = 0
    slips: int = 0
    replans: int = 0
    replans_after_slip: int = 0
    replans_after_evasion: int = 0
    engaged_turns: int = 0
    game_nodes: int = 0
    battery_left: float = 0.0
    trace: list = field(default_factory=list)


class TripGame:
    """One game: a van drives a delivery trip (depot -> stops -> depot) while a chaser tries
    to intercept it.  Far from the chaser the van follows its OEL A* route; inside the engage
    radius it decides with Alpha-Beta (or Minimax) on the 7 x 7 game.  After every slip or
    evasive move it REPLANS with plan(start, goals)."""

    def __init__(self, city, stops, weights=None, policy="alphabeta", depth=4, seed=0,
                 chaser_start=None, chaser_depth=None, slip=None, battery=None, window=7,
                 engage=5, sense=7, ordering=True, record=False, risk=None, settings=None,
                 patience=12, boldness=3.0, avoid=True, limit_factor=3.0):
        self.city = city
        self.w = city.world
        self.stops = [tuple(s) for s in stops]
        self.policy = policy
        self.depth = depth
        self.rng = np.random.default_rng(seed)
        self.chaser_depth = chaser_depth if chaser_depth is not None else self.w.rival_depth
        self.slip = self.w.slip if slip is None else slip
        self.weights = weights or Weights()
        self.eval = VanEval(city, self.weights)
        self.bold = Weights(**{**self.weights.__dict__, "progress": self.weights.progress * boldness})
        self.patience = patience
        self.limit_factor = limit_factor
        self.avoid = avoid and policy != "planner"
        self.game = RivalGame(city, self.eval, window=window, ordering=ordering)
        self.chaser_game = RivalGame(city, ChaserEval(), window=2 * sense + 1, ordering=True)
        self.engage = engage
        self.sense = sense
        self.record = record
        self.risk = risk
        plan0 = city.trip(self.stops, risk=risk)
        self.planned_cost = plan0.cost
        self.battery0 = battery if battery is not None else max(1.6 * plan0.cost, 300.0)
        self.chaser_home = chaser_start or self._pick_chaser_start()

    def _pick_chaser_start(self, min_dist=10):
        """Same rule as the OEL: a random free cell at least 10 steps from the depot."""
        free = self.city.free_cells
        avoid = {self.w.depot, *self.stops}
        cand = [c for c in free if c not in avoid and manhattan(c, self.w.depot) >= min_dist]
        return cand[int(self.rng.integers(len(cand)))]

    def _step(self, cell, act):
        """Stochastic world: with prob. `slip` a move goes sideways (OEL slip model)."""
        w = self.w
        if act == WAIT:
            return cell, 1.0, False
        if act != TELEPORT and self.rng.random() < self.slip:
            sact = PERP[act][int(self.rng.integers(2))]
            tgt = w.move_target(cell, sact)
            if tgt is None:
                return cell, float(w.cost_map[cell]), True
            return tgt, float(w.cost_map[tgt]), True
        tgt = w.move_target(cell, act)
        if tgt is None:
            return cell, float(w.cost_map[cell]), False
        return tgt, (w.tunnel_cost if act == TELEPORT else float(w.cost_map[tgt])), False

    def _avoid_layer(self, chaser):
        """Rival-aware replanning: temporary cost multiplier around the chaser (x4 within 2
        cells, x2 within 4), on top of the risk layer if there is one."""
        n = self.w.n
        rr, cc = np.divmod(np.arange(n * n), n)
        d = np.abs(rr - chaser[0]) + np.abs(cc - chaser[1])
        m = np.where(d <= 2, 4.0, np.where(d <= 4, 2.0, 1.0))
        if self.risk is not None:
            m = m * np.asarray(self.risk, dtype=float).ravel()
        return m

    def _route(self, cell, remaining, chaser=None):
        goals = list(remaining)
        risk = self.risk
        if chaser is not None and self.avoid and manhattan(cell, chaser) <= self.sense:
            risk = self._avoid_layer(chaser)
        r = self.city.plan(cell, goals, risk=risk) if goals else None
        if goals and not r.found:
            return None
        cells = r.cells if goals else [cell]
        acts = r.actions if goals else []
        back = self.city.plan(cells[-1], [self.w.depot], risk=risk)
        if not back.found:
            return None
        return cells + back.cells[1:], acts + back.actions

    def _chaser_step(self, a, r, bat, remaining):
        w = self.w
        if manhattan(a, r) <= self.sense:
            act, _v, _n = self.chaser_game.decide_chaser(a, r, bat, remaining, self.chaser_depth)
            nr = apply(w, r, act)
            return nr if nr is not None else r
        moves = [nx for nx, _c, ac in w.neighbors(r, allow_tunnels=False) if nx != w.depot]
        if not moves:
            return r
        if manhattan(r, self.chaser_home) > 3 and self.rng.random() < 0.7:
            return min(moves, key=lambda c: manhattan(c, self.chaser_home))
        return moves[int(self.rng.integers(len(moves)))]

    def run(self, max_steps=None) -> GameResult:
        w = self.w
        res = GameResult(n_targets=len(self.stops))
        cell, chaser, bat = w.depot, self.chaser_home, self.battery0
        remaining = list(self.stops)
        route = self._route(cell, remaining)
        if route is None:
            res.outcome, res.reason = "draw", "no_route"
            return res
        cells, acts = route
        k = 0
        limit = max_steps or int(self.limit_factor * len(acts)) + 30
        dirty = False
        left_depot = False
        best_d, stall = {}, 0
        for step in range(limit):
            if dirty or k >= len(acts):
                route = self._route(cell, remaining, chaser)
                res.replans += 1
                if route is None:
                    break
                cells, acts = route
                k = 0
                dirty = False
            nodes = 0
            engaged = self.policy != "planner" and manhattan(cell, chaser) <= self.engage \
                and cell != w.depot
            if engaged:
                tg = remaining + [w.depot]
                self.eval.set_targets(tg)
                # stalemate breaker (OEL Part C): no progress for `patience` turns -> bolder
                d_now = self.eval.target_maps[0][w.idx(cell)]
                if d_now < best_d.get(tg[0], float("inf")) - 1e-9:
                    best_d[tg[0]], stall = d_now, 0
                else:
                    stall += 1
                self.eval.weights = self.bold if (self.patience and stall >= self.patience)                     else self.weights
                act, _v, nodes = self.game.decide_van(cell, chaser, bat, tg, self.depth,
                                                      algorithm=self.policy)
                res.engaged_turns += 1
                res.game_nodes += nodes
                if k >= len(acts) or act != acts[k]:
                    dirty = True
                    res.replans_after_evasion += 1
            else:
                act = acts[k] if k < len(acts) else WAIT
            new, cost, slipped = self._step(cell, act)
            res.cost += cost
            bat -= cost
            res.steps += 1
            if slipped:
                res.slips += 1
                res.replans_after_slip += 1
                dirty = True
            elif not dirty:
                k += 1
            prev = cell
            cell = new
            if cell != w.depot:
                left_depot = True
            if cell in remaining:
                remaining.remove(cell)
                res.delivered += 1
            if self.record:
                res.trace.append({"van": cell, "chaser": chaser, "battery": bat,
                                  "slipped": slipped, "engaged": engaged,
                                  "delivered": res.delivered, "nodes": nodes, "act": act,
                                  "center": self.game.center if engaged else None,
                                  "replan": dirty, "remaining": list(remaining),
                                  "plan": cells[k:] if not dirty else []})
            if cell == chaser:
                res.outcome, res.reason = "loss", "intercepted"
                break
            if not remaining and cell == w.depot and left_depot:
                res.outcome, res.reason = "win", "trip_complete"
                break
            if bat <= 0:
                res.outcome, res.reason = "loss", "battery"
                break
            prev_ch = chaser
            chaser = self._chaser_step(cell, chaser, bat, remaining + [w.depot])
            if chaser == cell or (chaser == prev and prev_ch == cell):
                res.outcome, res.reason = "loss", "intercepted"
                if self.record:
                    res.trace.append({"van": cell, "chaser": chaser, "battery": bat,
                                      "slipped": False, "engaged": engaged,
                                      "delivered": res.delivered})
                break
        else:
            res.reason = "step_limit"
        if res.outcome == "draw" and not res.reason:
            res.reason = "step_limit"
        res.battery_left = bat
        return res


def node_counts(city, positions, depths, weights=None, window=7):
    """Nodes searched by Minimax and Alpha-Beta (with/without ordering) from the same
    positions.  positions = [(van, chaser, battery, targets), ...]"""
    rows = []
    ev = VanEval(city, weights or Weights())
    for d in depths:
        tot = {"minimax": 0, "alphabeta_noorder": 0, "alphabeta": 0}
        times = {k: 0.0 for k in tot}
        agree = 0
        for (a, r, bat, tg) in positions:
            ev.set_targets(tg)
            acts = {}
            for name, algo, order in [("minimax", "minimax", False),
                                      ("alphabeta_noorder", "alphabeta", False),
                                      ("alphabeta", "alphabeta", True)]:
                g = RivalGame(city, ev, window=window, ordering=order)
                t0 = time.perf_counter()
                act, val, nodes = g.decide_van(a, r, bat, tg, d, algorithm=algo)
                times[name] += time.perf_counter() - t0
                tot[name] += nodes
                acts[name] = val
            agree += abs(acts["minimax"] - acts["alphabeta"]) < 1e-6
        k = len(positions)
        rows.append({"depth": d, "minimax_nodes": tot["minimax"] / k,
                     "ab_noorder_nodes": tot["alphabeta_noorder"] / k,
                     "ab_ordered_nodes": tot["alphabeta"] / k,
                     "saving_%": 100 * (1 - tot["alphabeta"] / max(1, tot["minimax"])),
                     "minimax_ms": 1000 * times["minimax"] / k,
                     "ab_ms": 1000 * times["alphabeta"] / k,
                     "same_value": f"{agree}/{k}"})
    return rows
