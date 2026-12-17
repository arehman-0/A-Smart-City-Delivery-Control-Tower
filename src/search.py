"""Part B - Uninformed and informed search, written from scratch.

Every algorithm works on any problem object with
    .initial, .is_goal(state), .successors(state) -> [(action, next_state, step_cost)]
and returns a SearchResult with the instrumentation needed for the report:
nodes expanded / generated, peak number of stored nodes (memory), runtime and cost.

No library search code is used (no networkx, simpleai, AIMA).
"""
from __future__ import annotations

import heapq
import time
import tracemalloc
from collections import deque
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    cost: float = INF
    actions: list = field(default_factory=list)
    states: list = field(default_factory=list)
    expanded: int = 0
    generated: int = 0
    peak_stored: int = 0          # max nodes held in memory (frontier + explored/path)
    runtime_s: float = 0.0
    peak_mem_kb: float = 0.0      # tracemalloc peak (only when measured)
    status: str = "ok"            # ok | no_solution | cutoff | memory_limit | node_budget
    extra: dict = field(default_factory=dict)

    @property
    def steps(self):
        return len(self.actions)


def _reconstruct(parent, goal):
    states, actions, costs = [goal], [], []
    s = goal
    while parent[s][0] is not None:
        p, a, c = parent[s]
        states.append(p); actions.append(a); costs.append(c)
        s = p
    states.reverse(); actions.reverse()
    return states, actions, float(sum(costs))


# --------------------------------------------------------------------------- BFS
def bfs(problem, max_nodes=None, trace=None) -> SearchResult:
    """Breadth-first graph search, early goal test. Optimal in #actions, not in cost."""
    t0 = time.perf_counter()
    start = problem.initial
    res = SearchResult("BFS", False)
    if problem.is_goal(start):
        res.found, res.cost, res.states = True, 0.0, [start]
        return res
    parent = {start: (None, None, 0.0)}
    q = deque([start])
    peak = 1
    while q:
        s = q.popleft()
        res.expanded += 1
        if trace is not None:          # expansion order (used only by the animation)
            trace.append(s)
        for a, t, c in problem.successors(s):
            res.generated += 1
            if t in parent:
                continue
            parent[t] = (s, a, c)
            if problem.is_goal(t):
                res.states, res.actions, res.cost = _reconstruct(parent, t)
                res.found = True
                res.peak_stored = max(peak, len(parent))
                res.runtime_s = time.perf_counter() - t0
                return res
            q.append(t)
        peak = max(peak, len(parent))
        if max_nodes and len(parent) > max_nodes:
            res.status = "memory_limit"; break
    res.status = res.status if res.status != "ok" else "no_solution"
    res.peak_stored = peak
    res.runtime_s = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- UCS
def ucs(problem, max_nodes=None, trace=None) -> SearchResult:
    """Uniform-cost search (Dijkstra on the state space). Optimal in cost."""
    t0 = time.perf_counter()
    start = problem.initial
    res = SearchResult("UCS", False)
    g = {start: 0.0}
    parent = {start: (None, None, 0.0)}
    pq = [(0.0, 0, start)]
    closed = set()
    cnt = 0
    peak = 1
    while pq:
        gs, _, s = heapq.heappop(pq)
        if s in closed or gs > g[s]:
            continue
        if problem.is_goal(s):
            res.states, res.actions, res.cost = _reconstruct(parent, s)
            res.found = True
            break
        closed.add(s)
        res.expanded += 1
        if trace is not None:          # expansion order (used only by the animation)
            trace.append(s)
        for a, t, c in problem.successors(s):
            res.generated += 1
            ng = gs + c
            if ng < g.get(t, INF):
                g[t] = ng
                parent[t] = (s, a, c)
                cnt += 1
                heapq.heappush(pq, (ng, cnt, t))
        stored = len(g) + len(pq)
        if stored > peak:
            peak = stored
        if max_nodes and stored > max_nodes:
            res.status = "memory_limit"; break
    if not res.found and res.status == "ok":
        res.status = "no_solution"
    res.peak_stored = peak
    res.runtime_s = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- Greedy
def greedy(problem, h, max_nodes=None) -> SearchResult:
    """Greedy best-first graph search: f(n) = h(n). Fast, not optimal."""
    t0 = time.perf_counter()
    start = problem.initial
    res = SearchResult("Greedy", False)
    parent = {start: (None, None, 0.0)}
    pq = [(h(start), 0, start)]
    closed = set()
    cnt, peak = 0, 1
    while pq:
        _, _, s = heapq.heappop(pq)
        if s in closed:
            continue
        if problem.is_goal(s):
            res.states, res.actions, res.cost = _reconstruct(parent, s)
            res.found = True
            break
        closed.add(s)
        res.expanded += 1
        for a, t, c in problem.successors(s):
            res.generated += 1
            if t in parent:
                continue
            ht = h(t)
            if ht == INF:
                continue
            parent[t] = (s, a, c)
            cnt += 1
            heapq.heappush(pq, (ht, cnt, t))
        stored = len(parent) + len(pq)
        if stored > peak:
            peak = stored
        if max_nodes and stored > max_nodes:
            res.status = "memory_limit"; break
    if not res.found and res.status == "ok":
        res.status = "no_solution"
    res.peak_stored = peak
    res.runtime_s = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- A*
def astar(problem, h, weight: float = 1.0, max_nodes=None, check_consistency=False,
          name=None, trace=None) -> SearchResult:
    """A* graph search with f = g + weight*h.

    * weight = 1: optimal when h is admissible (states are re-opened if a cheaper path is
      found, so optimality does not need consistency).
    * weight > 1: weighted A* (inadmissible but faster) - used for the gap experiment.
    * check_consistency: counts edges with h(s) > c(s,s') + h(s') (empirical test)."""
    t0 = time.perf_counter()
    start = problem.initial
    res = SearchResult(name or ("A*" if weight == 1 else f"WA*(w={weight:g})"), False)
    h0 = h(start)
    g = {start: 0.0}
    hcache = {start: h0}
    parent = {start: (None, None, 0.0)}
    pq = [(weight * h0, h0, 0, start)]
    closed = set()
    cnt, peak, reopened = 0, 1, 0
    checks = violations = 0
    worst_violation = 0.0
    while pq:
        f, _, _, s = heapq.heappop(pq)
        gs = g[s]
        if s in closed or f > gs + weight * hcache[s] + 1e-9:
            continue
        if problem.is_goal(s):
            res.states, res.actions, res.cost = _reconstruct(parent, s)
            res.found = True
            break
        closed.add(s)
        res.expanded += 1
        if trace is not None:          # expansion order (used only by the animation)
            trace.append(s)
        hs = hcache[s]
        for a, t, c in problem.successors(s):
            res.generated += 1
            ht = hcache.get(t)
            if ht is None:
                ht = h(t)
                hcache[t] = ht
            if check_consistency and ht != INF:
                checks += 1
                if hs > c + ht + 1e-9:
                    violations += 1
                    worst_violation = max(worst_violation, hs - c - ht)
            if ht == INF:
                continue
            ng = gs + c
            if ng < g.get(t, INF) - 1e-12:
                if t in closed:
                    closed.discard(t); reopened += 1
                g[t] = ng
                parent[t] = (s, a, c)
                cnt += 1
                heapq.heappush(pq, (ng + weight * ht, ht, cnt, t))
        stored = len(g) + len(pq)
        if stored > peak:
            peak = stored
        if max_nodes and stored > max_nodes:
            res.status = "memory_limit"; break
    if not res.found and res.status == "ok":
        res.status = "no_solution"
    res.peak_stored = peak
    res.runtime_s = time.perf_counter() - t0
    res.extra = {"reopened": reopened, "consistency_checks": checks,
                 "consistency_violations": violations, "worst_violation": worst_violation}
    return res


# --------------------------------------------------------------------------- DLS / IDS
def dls(problem, limit: int, node_budget=None, _stats=None, cycle_check=True) -> SearchResult:
    """Depth-limited DFS with an explicit stack (no recursion limit).

    Revisits are avoided ONLY along the current path (set `on_path`), so memory is
    O(b*d) - this is what makes IDS usable under a tight memory limit."""
    t0 = time.perf_counter()
    start = problem.initial
    res = SearchResult(f"DLS(l={limit})", False)
    if problem.is_goal(start):
        res.found, res.cost, res.states = True, 0.0, [start]
        return res
    stack = [(start, iter(problem.successors(start)))]
    on_path = {start}
    actions, costs = [], []
    res.expanded = 1
    peak = 1
    cutoff = False
    pruned_cycles = 0
    while stack:
        s, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            stack.pop(); on_path.discard(s)
            if actions:
                actions.pop(); costs.pop()
            continue
        a, t, c = nxt
        res.generated += 1
        if cycle_check and t in on_path:     # cycle on the current path -> skip
            pruned_cycles += 1
            continue
        depth = len(stack)                   # depth of t
        if problem.is_goal(t):
            res.found = True
            res.actions = actions + [a]
            res.cost = float(sum(costs) + c)
            res.states = [x for x, _ in stack] + [t]
            break
        if depth >= limit:
            cutoff = True
            continue
        res.expanded += 1
        stack.append((t, iter(problem.successors(t))))
        on_path.add(t); actions.append(a); costs.append(c)
        if len(stack) > peak:
            peak = len(stack)
        if node_budget and (res.expanded + (_stats or 0)) > node_budget:
            res.status = "node_budget"
            break
    if not res.found and res.status == "ok":
        res.status = "cutoff" if cutoff else "no_solution"
    # each stack frame holds the state plus its successor list (<= 5 entries)
    res.peak_stored = peak * 6
    res.runtime_s = time.perf_counter() - t0
    res.extra = {"pruned_on_path": pruned_cycles, "max_depth_reached": peak}
    return res


def ids(problem, max_depth: int = 60, node_budget=None, cycle_check=True) -> SearchResult:
    """Iterative deepening: DLS with limit 0, 1, 2, ... (complete, O(b*d) memory)."""
    t0 = time.perf_counter()
    total = SearchResult("IDS", False)
    pruned = 0
    for limit in range(max_depth + 1):
        r = dls(problem, limit, node_budget=node_budget, _stats=total.expanded, cycle_check=cycle_check)
        total.expanded += r.expanded
        total.generated += r.generated
        total.peak_stored = max(total.peak_stored, r.peak_stored)
        pruned += r.extra.get("pruned_on_path", 0)
        if r.found:
            total.found, total.cost, total.actions, total.states = True, r.cost, r.actions, r.states
            total.extra = {"depth": limit, "pruned_on_path": pruned}
            break
        if r.status == "node_budget":
            total.status = "node_budget"
            total.extra = {"depth": limit, "pruned_on_path": pruned}
            break
        if r.status == "no_solution":
            total.status = "no_solution"
            break
    else:
        total.status = "cutoff"
    total.runtime_s = time.perf_counter() - t0
    return total


# --------------------------------------------------------------------------- runner
def run(algorithm: str, problem, h=None, weight=1.0, measure_memory=False, **kw) -> SearchResult:
    """Dispatch by name; optionally measure the tracemalloc peak (slower, separate run)."""
    fns = {
        "bfs": lambda: bfs(problem, **kw),
        "ucs": lambda: ucs(problem, **kw),
        "greedy": lambda: greedy(problem, h, **kw),
        "astar": lambda: astar(problem, h, weight=weight, **kw),
        "ids": lambda: ids(problem, **kw),
    }
    if algorithm.startswith("dls"):
        limit = int(algorithm.split(":")[1]) if ":" in algorithm else 30
        fn = lambda: dls(problem, limit, **kw)
    else:
        fn = fns[algorithm]
    if not measure_memory:
        return fn()
    tracemalloc.start()
    r = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    r.peak_mem_kb = peak / 1024
    return r


ALGORITHMS = ["bfs", "ucs", "dls", "ids", "greedy", "astar"]
