"""Part C - The rival (chaser) as a two-player zero-sum game on a REDUCED board.

Full-grid game search is too large (1151^2 joint positions x masks), so every decision is
made on a local W x W window centred on our agent at the moment of the decision:

  state      = (agent_cell, rival_cell)               (+ "target reached" terminal)
  MAX        = our van:   legal moves (one-way aware) + TELEPORT + WAIT
  MIN        = the chaser: legal moves + WAIT (cannot use tunnels, cannot enter the depot)
  terminals  = capture (same cell or swap)  -> -BIG
               van reaches its current target (next stop / depot) -> +BIG
               van teleports out of the window -> leaf (rival cannot follow)
  leaves     = our evaluation function E(s) (see AgentEval)

Minimax and Alpha-Beta are written from scratch; Alpha-Beta uses our own move ordering.
Both search ALL plies deterministically - the slip is only applied by the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.world import DIRS, PERP, TELEPORT, World

BIG = 10_000.0
WAIT = 5


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# --------------------------------------------------------------------------- evaluation
@dataclass
class EvalWeights:
    progress: float = 1.0      # f1: -(exact remaining cost to target)/c_min
    safety: float = 2.0        # f2: min(manhattan(van, rival), 6)
    mobility: float = 0.5      # f3: # legal exits of the van - # exits of rival
    tunnel: float = 0.5        # f4: tunnel-escape margin (rival dist - van dist to nearest mouth)
    terrain: float = 0.3       # f5: -terrain cost under the van / c_min

    def as_tuple(self):
        return (self.progress, self.safety, self.mobility, self.tunnel, self.terrain)


class AgentEval:
    """Our evaluation function E(s) = sum_i w_i * f_i(s) (agent's point of view)."""

    FEATURES = ["progress", "safety", "mobility", "tunnel", "terrain"]

    def __init__(self, world: World, weights: EvalWeights, safety_cap: int = 6):
        self.w = world
        self.weights = weights
        self.cap = safety_cap
        self.mouths = [m for pair in world.tunnels for m in pair]
        n = world.n
        self.exits = [[len(world.neighbors((r, c), allow_tunnels=False)) for c in range(n)]
                      for r in range(n)]
        self.target_dist = None            # set per decision: list over flat cells

    def set_target(self, dist_list):
        self.target_dist = dist_list

    def features(self, a, r):
        w = self.w
        prog = -self.target_dist[a[0] * w.n + a[1]] / w.c_min
        safety = min(manhattan(a, r), self.cap)
        mob = self.exits[a[0]][a[1]] - 0.5 * self.exits[r[0]][r[1]]
        if self.mouths:
            m = min(self.mouths, key=lambda x: manhattan(a, x))
            tun = max(-5, min(5, manhattan(r, m) - manhattan(a, m)))
        else:
            tun = 0.0
        terr = -w.cost_map[a] / w.c_min
        return (prog, safety, mob, tun, terr)

    def __call__(self, a, r):
        f = self.features(a, r)
        wt = self.weights.as_tuple()
        return sum(x * y for x, y in zip(f, wt))


class ChaserEval:
    """The rival's own (simpler) evaluation: it wants to be close to the van."""

    def __init__(self, world):
        self.w = world

    def __call__(self, a, r):
        return float(manhattan(a, r))      # agent's view: bigger = safer


# --------------------------------------------------------------------------- search
class GameSearch:
    def __init__(self, world: World, evaluator, window: int = 9, ordering: bool = True,
                 rival_uses_tunnels: bool = False):
        self.w = world
        self.eval = evaluator
        self.half = window // 2
        self.ordering = ordering
        self.rival_tunnels = rival_uses_tunnels
        self.nodes = 0
        self.center = None
        self.target = None

    # ---- move generation on the reduced board
    def _inside(self, cell):
        return (abs(cell[0] - self.center[0]) <= self.half
                and abs(cell[1] - self.center[1]) <= self.half)

    def agent_moves(self, a, r):
        mv = [(WAIT, a)]
        for nxt, _c, act in self.w.neighbors(a, allow_tunnels=True):
            if act == TELEPORT or self._inside(nxt):
                mv.append((act, nxt))
        if self.ordering:
            # OUR ordering for MAX: target-reaching first, then teleport escapes when the
            # rival is close, then by exact distance-to-target, then away from rival.
            td = self.eval.target_dist if hasattr(self.eval, "target_dist") and self.eval.target_dist else None
            n = self.w.n

            def key(m):
                act, c = m
                if c == self.target:
                    return (-2, 0, 0)
                if act == TELEPORT and manhattan(a, r) <= 3:
                    return (-1, 0, 0)
                d = td[c[0] * n + c[1]] if td else 0
                return (0, d, -manhattan(c, r))
            mv.sort(key=key)
        return mv

    def rival_moves(self, a, r):
        mv = [(WAIT, r)]
        for nxt, _c, act in self.w.neighbors(r, allow_tunnels=self.rival_tunnels):
            if nxt == self.w.depot:            # depot is a safe zone
                continue
            if act == TELEPORT or self._inside(nxt):
                mv.append((act, nxt))
        if self.ordering:                      # MIN: most threatening first
            mv.sort(key=lambda m: manhattan(m[1], a))
        return mv

    # ---- terminal test
    def _terminal(self, a, r, prev_a=None, prev_r=None):
        if a == r or (prev_a is not None and prev_a == r and prev_r == a):
            return -BIG
        if a == self.target:
            return BIG
        return None

    @staticmethod
    def _tv(t, ply):
        """Terminal value: prefer quick wins and slow losses."""
        return t - ply if t > 0 else t + ply

    # ---- plain Minimax
    def minimax(self, a, r, depth, max_turn, ply=0):
        self.nodes += 1
        if depth == 0 or not self._inside(a):
            return self.eval(a, r)
        if max_turn:
            best = -float("inf")
            for _act, na in self.agent_moves(a, r):
                t = self._terminal(na, r)
                if t is not None:
                    self.nodes += 1
                    v = self._tv(t, ply)
                else:
                    v = self.minimax(na, r, depth - 1, False, ply + 1)
                best = max(best, v)
            return best
        best = float("inf")
        for _act, nr in self.rival_moves(a, r):
            t = self._terminal(a, nr)
            if t is not None:
                self.nodes += 1
                v = self._tv(t, ply)
            else:
                v = self.minimax(a, nr, depth - 1, True, ply + 1)
            best = min(best, v)
        return best

    # ---- Alpha-Beta
    def alphabeta(self, a, r, depth, alpha, beta, max_turn, ply=0):
        self.nodes += 1
        if depth == 0 or not self._inside(a):
            return self.eval(a, r)
        if max_turn:
            v = -float("inf")
            for _act, na in self.agent_moves(a, r):
                t = self._terminal(na, r)
                if t is not None:
                    self.nodes += 1
                    child = self._tv(t, ply)
                else:
                    child = self.alphabeta(na, r, depth - 1, alpha, beta, False, ply + 1)
                v = max(v, child)
                alpha = max(alpha, v)
                if alpha >= beta:
                    break                      # beta cut-off
            return v
        v = float("inf")
        for _act, nr in self.rival_moves(a, r):
            t = self._terminal(a, nr)
            if t is not None:
                self.nodes += 1
                child = self._tv(t, ply)
            else:
                child = self.alphabeta(a, nr, depth - 1, alpha, beta, True, ply + 1)
            v = min(v, child)
            beta = min(beta, v)
            if alpha >= beta:
                break                          # alpha cut-off
        return v

    # ---- Expectiminimax (chance-aware extension, NOT used by the deterministic baseline)
    def _outcomes(self, a, act, na):
        """Slip model of the simulator: intended move w.p. 1-p, each perpendicular w.p. p/2
        (an illegal slipped move leaves the van in place). WAIT / TELEPORT never slip."""
        p = self.w.slip
        if act in (WAIT, TELEPORT) or p <= 0:
            return [(1.0, na)]
        out = [(1.0 - p, na)]
        for d in PERP[act]:
            t = self.w.move_target(a, d)
            out.append((p / 2, t if t is not None else a))
        return out

    def expectimax(self, a, r, depth, max_turn, ply=0):
        self.nodes += 1
        if depth == 0 or not self._inside(a):
            return self.eval(a, r)
        if max_turn:
            best = -float("inf")
            for act, na in self.agent_moves(a, r):
                ev = 0.0
                for prob, oa in self._outcomes(a, act, na):
                    t = self._terminal(oa, r)
                    if t is not None:
                        self.nodes += 1
                        v = self._tv(t, ply)
                    else:
                        v = self.expectimax(oa, r, depth - 1, False, ply + 1)
                    ev += prob * v
                best = max(best, ev)
            return best
        best = float("inf")
        for _act, nr in self.rival_moves(a, r):
            t = self._terminal(a, nr)
            if t is not None:
                self.nodes += 1
                v = self._tv(t, ply)
            else:
                v = self.expectimax(a, nr, depth - 1, True, ply + 1)
            best = min(best, v)
        return best

    # ---- root decisions
    def decide_agent(self, a, r, target, depth, algorithm="alphabeta"):
        """Best action for our van (MAX). Returns (action, value, nodes)."""
        self.center, self.target, self.nodes = a, target, 0
        best_act, best_v = WAIT, -float("inf")
        alpha, beta = -float("inf"), float("inf")
        for act, na in self.agent_moves(a, r):
            if algorithm == "expectimax":
                v = 0.0
                for prob, oa in self._outcomes(a, act, na):
                    t = self._terminal(oa, r)
                    if t is not None:
                        self.nodes += 1
                        v += prob * t
                    else:
                        v += prob * self.expectimax(oa, r, depth - 1, False, 1)
                if v > best_v:
                    best_act, best_v = act, v
                continue
            t = self._terminal(na, r)
            if t is not None:
                v = t
                self.nodes += 1
            elif algorithm == "minimax":
                v = self.minimax(na, r, depth - 1, False, 1)
            else:
                v = self.alphabeta(na, r, depth - 1, alpha, beta, False, 1)
            if v > best_v:
                best_act, best_v = act, v
            alpha = max(alpha, best_v)
        return best_act, best_v, self.nodes

    def decide_rival(self, a, r, depth, algorithm="alphabeta"):
        """Best action for the chaser (MIN at the root)."""
        self.center, self.target, self.nodes = r, None, 0
        best_act, best_v = WAIT, float("inf")
        alpha, beta = -float("inf"), float("inf")
        for act, nr in self.rival_moves(a, r):
            t = self._terminal(a, nr)
            if t is not None:
                v = t
                self.nodes += 1
            elif algorithm == "minimax":
                v = self.minimax(a, nr, depth - 1, True, 1)
            else:
                v = self.alphabeta(a, nr, depth - 1, alpha, beta, True, 1)
            if v < best_v:
                best_act, best_v = act, v
            beta = min(beta, best_v)
        return best_act, best_v, self.nodes


def apply_action(world: World, cell, act):
    if act == WAIT:
        return cell
    return world.move_target(cell, act)
