"""Part C/E - Stochastic simulator: our van vs the chaser, with slips and replanning.

Each turn:
  1. Our van chooses an action
       * far from the rival  -> next action of the current A* plan (h_TDM)
       * rival within `engage_radius` -> Alpha-Beta (or Minimax) on the reduced game
  2. The SIMULATOR executes it; with probability p the move slips sideways
     (the game search assumed it would not).
  3. After every slip (and after every evasive deviation) the van REPLANS with A*.
  4. The chaser moves (depth-limited game search when it senses the van, else patrols).
Outcomes: WIN = all parcels delivered, LOSS = captured, DRAW = step limit reached.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from src.game import WAIT, AgentEval, ChaserEval, EvalWeights, GameSearch, apply_action, manhattan
from src.heuristics import HeuristicFactory
from src.problem import DeliveryProblem, popcount
from src.search import astar
from src.world import TELEPORT, World


@dataclass
class EpisodeResult:
    outcome: str = "draw"
    cost: float = 0.0
    steps: int = 0
    delivered: int = 0
    planned_cost: float = 0.0
    slips: int = 0
    replans: int = 0
    replans_after_slip: int = 0
    replan_time_s: float = 0.0
    engaged_turns: int = 0
    game_nodes: int = 0
    engaged_slips: int = 0
    eval_drop_on_slip: float = 0.0
    danger_slips: int = 0           # slip landed the van next to the rival
    capture_after_slip: bool = False
    teleports: int = 0
    bold_turns: int = 0             # turns played with the stalemate-breaker weights
    trace: list = field(default_factory=list)


def pick_rival_start(world: World, rng, min_dist=10):
    free = np.argwhere(world.free)
    reserved = {world.depot, *world.stops}
    while True:
        c = tuple(map(int, free[int(rng.integers(len(free)))]))
        if c not in reserved and manhattan(c, world.depot) >= min_dist:
            return c


class Simulator:
    def __init__(self, world: World, weights: EvalWeights | None = None, policy="alphabeta",
                 seed=0, rival_start=None, record=False, ordering=True, problem=None,
                 max_steps=None):
        self.w = world
        s = world.settings
        self.policy = policy                  # planner | alphabeta | minimax
        self.rng = np.random.default_rng(seed)
        self.record = record
        self.max_steps_override = max_steps
        # a (possibly constrained) problem, e.g. from the LLM dispatcher
        self.base = problem if problem is not None else DeliveryProblem(world)
        self.initial = self.base.initial
        self.hf = HeuristicFactory(self.base)
        self.h = self.hf.make("tdm")
        self.node_of_cell = {c: k for k, c in enumerate(self.hf.nodes)}
        self.weights = weights or EvalWeights()
        # stalemate breaker: after `patience` engaged turns without progress towards the
        # current target, temporarily multiply the progress weight by `boldness`
        self.bold_weights = EvalWeights(**{**self.weights.__dict__,
                                           "progress": self.weights.progress * s.boldness})
        self.patience = s.patience
        self.agent_eval = AgentEval(world, self.weights)
        self.agent_game = GameSearch(world, self.agent_eval, window=s.game_window,
                                     ordering=ordering, rival_uses_tunnels=s.rival_uses_tunnels)
        self.rival_game = GameSearch(world, ChaserEval(world), window=2 * s.rival_sense_radius + 1,
                                     ordering=True, rival_uses_tunnels=s.rival_uses_tunnels)
        self.engage = s.engage_radius
        self.depth = s.agent_depth
        self.sense = s.rival_sense_radius
        self.rival_home = rival_start or pick_rival_start(world, self.rng)
        self.max_steps_factor = s.max_steps_factor

    # ------------------------------------------------------------------ planning
    def plan(self, cell_idx, mask, load):
        self.base.initial = (cell_idx, mask, load)
        r = astar(self.base, self.h)
        return r

    def _arrive(self, j, mask, load):
        p = self.base
        ks = p.stops_at.get(j)
        if ks is not None and load > 0:
            for k in ks:
                if load > 0 and p.allowed[k][mask]:
                    mask |= 1 << k
                    load -= 1
        if j == p.depot:
            load = min(p.capacity, popcount(p.goal_mask & ~mask))
        return mask, load

    def _next_target(self, plan_states):
        """Cell index of the next event (delivery or reload) along the plan."""
        prev = plan_states[0]
        for s in plan_states[1:]:
            if s[1] != prev[1] or s[2] > prev[2]:
                return s[0]
            prev = s
        return plan_states[-1][0]

    # ------------------------------------------------------------------ rival
    def rival_step(self, a, r):
        w = self.w
        if manhattan(a, r) <= self.sense:
            act, _v, nodes = self.rival_game.decide_rival(a, r, w.rival_depth)
            nr = apply_action(w, r, act)
            return (nr if nr is not None else r), nodes
        # patrol: drift back home, otherwise random legal move
        moves = [nxt for nxt, _c, act in w.neighbors(r, allow_tunnels=False) if nxt != w.depot]
        if not moves:
            return r, 0
        if manhattan(r, self.rival_home) > 3 and self.rng.random() < 0.7:
            return min(moves, key=lambda c: manhattan(c, self.rival_home)), 0
        return moves[int(self.rng.integers(len(moves)))], 0

    # ------------------------------------------------------------------ episode
    def run(self) -> EpisodeResult:
        w, p = self.w, self.base
        res = EpisodeResult()
        i0, mask, load = self.initial
        cell = w.cell(i0)
        rival = self.rival_home
        t0 = time.perf_counter()
        plan = self.plan(i0, mask, load)
        res.replan_time_s += time.perf_counter() - t0
        res.planned_cost = plan.cost
        if not plan.found:
            res.outcome = "no_plan"
            return res
        max_steps = int(self.max_steps_factor * max(plan.steps, 1)) + 20
        if self.max_steps_override:
            max_steps = min(max_steps, int(self.max_steps_override))
        actions, states, k = plan.actions, plan.states, 0
        dirty = False
        recent_slip = -10
        best_d, stall = {}, 0
        for step in range(max_steps):
            # ---------------- our decision
            nodes = 0
            engaged = self.policy != "planner" and manhattan(cell, rival) <= self.engage \
                and cell != w.depot
            if dirty or k >= len(actions):
                t0 = time.perf_counter()
                plan = self.plan(w.idx(cell), mask, load)
                res.replan_time_s += time.perf_counter() - t0
                res.replans += 1
                actions, states, k = plan.actions, plan.states, 0
                dirty = False
                if not plan.found:
                    break
            if engaged:
                tgt = w.cell(self._next_target(states[k:]))
                dist = self.hf.D[self.node_of_cell[w.idx(tgt)]]
                d_now = dist[w.idx(cell)]
                if d_now < best_d.get(tgt, float("inf")) - 1e-9:
                    best_d[tgt], stall = d_now, 0
                else:
                    stall += 1
                bold = self.patience > 0 and stall >= self.patience
                self.agent_eval.weights = self.bold_weights if bold else self.weights
                res.bold_turns += bold
                self.agent_eval.set_target(dist)
                act, _v, nodes = self.agent_game.decide_agent(cell, rival, tgt, self.depth,
                                                              algorithm=self.policy)
                res.engaged_turns += 1
                res.game_nodes += nodes
                if act != actions[k]:
                    dirty = True
            else:
                act = actions[k]
            # ---------------- simulator executes (slip!)
            predicted = apply_action(w, cell, act)
            if act == WAIT:
                new, cost, slipped = cell, float(w.cost_map[cell]), False
            else:
                new, cost, slipped = w.step(cell, act, self.rng)
            if act == TELEPORT and not slipped:
                res.teleports += 1
            res.cost += cost
            res.steps += 1
            if slipped:
                res.slips += 1
                recent_slip = step
                dirty = True
                res.replans_after_slip += 1
                if engaged:
                    res.engaged_slips += 1
                    if predicted is not None:
                        res.eval_drop_on_slip += self.agent_eval(predicted, rival) - self.agent_eval(new, rival)
                if manhattan(new, rival) <= 1:
                    res.danger_slips += 1
            elif not dirty:
                k += 1
            prev_cell = cell
            cell = new
            mask, load = self._arrive(w.idx(cell), mask, load)
            if self.record:
                res.trace.append({"agent": cell, "rival": rival, "mask": mask, "load": load,
                                  "slipped": slipped, "engaged": engaged, "cost": res.cost,
                                  "nodes": nodes, "action": act, "replan": dirty,
                                  "plan": [w.cell(st[0]) for st in states[k:]]})
            if cell == rival:
                res.outcome = "loss"
                res.capture_after_slip = step - recent_slip <= 2
                break
            if mask & p.goal_mask == p.goal_mask:
                res.outcome = "win"
                break
            # ---------------- rival moves
            prev_rival = rival
            rival, rn = self.rival_step(cell, rival)
            if rival == cell or (rival == prev_cell and prev_rival == cell):
                res.outcome = "loss"
                res.capture_after_slip = step - recent_slip <= 2
                if self.record:
                    res.trace.append({"agent": cell, "rival": rival, "mask": mask, "load": load,
                                      "slipped": False, "engaged": engaged, "cost": res.cost})
                break
        res.delivered = popcount(mask & p.goal_mask)
        return res
