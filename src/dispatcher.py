"""Part D - Dispatcher tools, validation layer, request set and scoring.

Tools exposed to the LLM (JSON-schema function calling):
  get_instance_info()            - what the city looks like
  plan_route(...)                - calls our Part B planners (with dispatcher constraints)
  simulate(steps)                - steps the stochastic world (slip + rival) with the last plan
  query_tunnels()                - TWIST TOOL: tunnel pairs, cost and how much each one saves
  check_one_way(row, col)        - TWIST TOOL: one-way direction / legal moves at a cell

Two executors:
  * validated  - every argument is checked against the instance BEFORE execution; invalid
                 calls are rejected with a precise error the LLM can react to.
  * naive      - arguments are used "as is" with lenient Python semantics (what a quick
                 prototype would do): unknown terrains are silently dropped, stop 0 becomes
                 index -1 (= stop 6), unknown keys raise TypeError, etc.
"""
from __future__ import annotations

import re
import time

from src.heuristics import HeuristicFactory
from src.problem import DeliveryProblem, distances_to
from src.search import astar, bfs, greedy, ids, ucs
from src.simulate import Simulator
from src.world import DIR_NAMES, TELEPORT, TERRAINS, World

ALGOS = ["astar", "ucs", "bfs", "greedy", "ids"]
DIR_WORD = {"N": "north", "S": "south", "E": "east", "W": "west"}

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_instance_info",
        "description": "Return the city: grid size, depot, delivery stops (ids and cells), terrain "
                       "costs, van capacity, tunnels count, rival type and slip probability.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "plan_route",
        "description": "Plan a delivery route with one of our search algorithms. Returns cost, "
                       "delivery order, nodes expanded and whether every constraint holds.",
        "parameters": {"type": "object", "properties": {
            "algorithm": {"type": "string", "enum": ALGOS,
                          "description": "search algorithm, default astar"},
            "stops": {"type": "array", "items": {"type": "integer"},
                      "description": "only deliver these stop ids (default: all)"},
            "first_stops": {"type": "array", "items": {"type": "integer"},
                            "description": "deliver these stop ids first, in this order"},
            "last_stop": {"type": "integer", "description": "stop id that must be delivered last"},
            "avoid_terrain": {"type": "array", "items": {"type": "string",
                                                         "enum": TERRAINS},
                              "description": "terrain types the van must not drive on"},
            "use_tunnels": {"type": "boolean", "description": "allow teleport tunnels (default true)"},
            "max_cost": {"type": "number", "description": "upper bound on the total route cost"},
            "start": {"type": "array", "items": {"type": "integer"},
                      "description": "[row, col] start cell (default: the depot)"},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "simulate",
        "description": "Execute the most recent plan in the real world (moves can slip, the "
                       "rival chases the van). Returns outcome, cost, slips and replans.",
        "parameters": {"type": "object", "properties": {
            "steps": {"type": "integer", "description": "maximum number of steps to simulate"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "query_tunnels",
        "description": "List the teleport tunnels: both mouths, teleport cost and the cost "
                       "saved compared with driving.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "check_one_way",
        "description": "Check whether a cell is part of a one-way street, its direction, and "
                       "which moves are legal from that cell.",
        "parameters": {"type": "object", "properties": {
            "row": {"type": "integer"}, "col": {"type": "integer"}},
            "required": ["row", "col"]}}},
]
SCHEMA_KEYS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"])
               for t in TOOL_SCHEMAS}


class DispatcherTools:
    def __init__(self, world: World, validate: bool = True, sim_seed: int = 7):
        self.w = world
        self.validate_on = validate
        self.sim_seed = sim_seed
        self.last_problem = None
        self.last_plan = None
        self.last_args = None
        self.plan_calls = []          # every executed plan (for scoring)
        self.calls = []               # every tool call (name, args, ok, error)

    # ================================================================== validation layer
    def validate(self, name, args):
        """Return (ok, normalised_args, errors)."""
        w, N = self.w, len(self.w.stops)
        errs = []
        if name not in SCHEMA_KEYS:
            return False, args, [f"unknown tool '{name}'. Valid: {sorted(SCHEMA_KEYS)}"]
        args = dict(args or {})
        extra = set(args) - SCHEMA_KEYS[name]
        if extra:
            errs.append(f"unknown argument(s) {sorted(extra)} for {name}; allowed {sorted(SCHEMA_KEYS[name])}")
        out = {}

        def as_int(v, what):
            try:
                if isinstance(v, bool):
                    raise ValueError
                return int(str(v).strip())
            except Exception:
                errs.append(f"{what} must be an integer, got {v!r}")
                return None

        def stop_list(v, what):
            if v is None:
                return None
            if not isinstance(v, (list, tuple)):
                v = [v]
            ids_ = [as_int(x, what) for x in v]
            for i in ids_:
                if i is not None and not 1 <= i <= N:
                    errs.append(f"{what}: stop id {i} does not exist (valid ids 1..{N})")
            if len(set(ids_)) != len(ids_):
                errs.append(f"{what}: duplicate stop ids {ids_}")
            return ids_

        if name == "plan_route":
            alg = str(args.get("algorithm", "astar")).lower().replace("*", "star").replace(" ", "")
            alg = {"a": "astar", "a_star": "astar", "uniformcost": "ucs", "breadthfirst": "bfs",
                   "greedybestfirst": "greedy", "best_first": "greedy"}.get(alg, alg)
            if alg not in ALGOS:
                errs.append(f"algorithm '{args.get('algorithm')}' not supported; use one of {ALGOS}")
            out["algorithm"] = alg
            stops = stop_list(args.get("stops"), "stops")
            first = stop_list(args.get("first_stops"), "first_stops")
            last = as_int(args["last_stop"], "last_stop") if args.get("last_stop") is not None else None
            if last is not None and not 1 <= last <= N:
                errs.append(f"last_stop: stop id {last} does not exist (valid ids 1..{N})")
            if stops is not None:
                for f in (first or []):
                    if f not in stops:
                        errs.append(f"first_stops contains {f} which is not in stops {stops}")
                if last is not None and last not in stops:
                    errs.append(f"last_stop {last} is not in stops {stops}")
            if last is not None and first and last in first:
                errs.append(f"stop {last} cannot be both first and last")
            out.update(stops=stops, first_stops=first or [], last_stop=last)
            av = args.get("avoid_terrain") or []
            if isinstance(av, str):
                av = [av]
            av = [str(t).lower().strip() for t in av]
            bad = [t for t in av if t not in TERRAINS]
            if bad:
                errs.append(f"unknown terrain(s) {bad}; valid: {TERRAINS}")
            if set(av) >= set(TERRAINS):
                errs.append("cannot avoid every terrain type")
            out["avoid_terrain"] = av
            ut = args.get("use_tunnels", True)
            if isinstance(ut, str):
                ut = ut.lower() not in ("false", "no", "0")
            out["use_tunnels"] = bool(ut)
            mc = args.get("max_cost")
            if mc is not None:
                try:
                    mc = float(mc)
                    if mc <= 0:
                        errs.append("max_cost must be positive")
                except Exception:
                    errs.append(f"max_cost must be a number, got {mc!r}")
            out["max_cost"] = mc
            st = args.get("start")
            if st is not None:
                try:
                    st = (int(st[0]), int(st[1]))
                    if not w.in_bounds(st):
                        errs.append(f"start {st} is outside the {w.n}x{w.n} grid")
                    elif not w.free[st]:
                        errs.append(f"start {st} is a blocked cell")
                except Exception:
                    errs.append(f"start must be [row, col], got {st!r}")
                    st = None
            out["start"] = st
            n_goal = len(stops) if stops is not None else N
            if alg == "ids" and n_goal > 1:
                errs.append("ids is only tractable for a single stop (memory-light but the full "
                            "tour is ~100 moves deep); use astar")
        elif name == "simulate":
            stp = args.get("steps")
            if stp is not None:
                stp = as_int(stp, "steps")
                if stp is not None and not 1 <= stp <= 2000:
                    errs.append("steps must be in 1..2000")
            if self.last_problem is None:
                errs.append("no plan to simulate: call plan_route first")
            out["steps"] = stp
        elif name == "check_one_way":
            r = as_int(args.get("row"), "row")
            c = as_int(args.get("col"), "col")
            if r is not None and c is not None and not w.in_bounds((r, c)):
                errs.append(f"cell ({r}, {c}) is outside the {w.n}x{w.n} grid")
            out.update(row=r, col=c)
        return (not errs), out, errs

    # ================================================================== naive argument use
    def naive_args(self, name, args):
        """What a quick prototype does: trust the LLM, coerce leniently, drop what it can't use."""
        args = dict(args or {})
        if name == "plan_route":
            alg = str(args.get("algorithm", "astar")).lower()
            av = args.get("avoid_terrain") or []
            if isinstance(av, str):
                av = [av]
            return {"algorithm": alg if alg in ALGOS else "astar",
                    "stops": args.get("stops"), "first_stops": args.get("first_stops") or [],
                    "last_stop": args.get("last_stop"),
                    "avoid_terrain": [t for t in av if t in TERRAINS],   # silently drops unknown
                    "use_tunnels": args.get("use_tunnels", True) not in (False, "false", "False"),
                    "max_cost": args.get("max_cost"), "start": args.get("start"),
                    **{k: v for k, v in args.items() if k not in SCHEMA_KEYS["plan_route"]}}
        return args

    # ================================================================== dispatch
    def call(self, name, args):
        t0 = time.perf_counter()
        if self.validate_on:
            ok, norm, errs = self.validate(name, args)
            if not ok:
                self.calls.append({"tool": name, "args": args, "ok": False, "error": errs,
                                   "blocked_by_validation": True})
                return {"error": "VALIDATION FAILED - call not executed", "problems": errs}
        else:
            norm = self.naive_args(name, args)
        try:
            fn = {"get_instance_info": self.get_instance_info, "plan_route": self.plan_route,
                  "simulate": self.simulate, "query_tunnels": self.query_tunnels,
                  "check_one_way": self.check_one_way}[name]
            obs = fn(**norm)
            self.calls.append({"tool": name, "args": args, "ok": True,
                               "ms": (time.perf_counter() - t0) * 1e3})
            return obs
        except Exception as e:  # naive mode: exceptions leak back to the LLM
            self.calls.append({"tool": name, "args": args, "ok": False,
                               "error": [f"{type(e).__name__}: {e}"]})
            return {"error": f"{type(e).__name__}: {e}"}

    # ================================================================== tools
    def get_instance_info(self):
        w = self.w
        return {"grid_size": w.n, "depot": list(w.depot),
                "stops": {str(i + 1): {"cell": list(s), "terrain": w.terrain_of(s)}
                          for i, s in enumerate(w.stops)},
                "terrain_cost": w.terrain_cost, "van_capacity": w.capacity,
                "n_tunnels": len(w.tunnels), "tunnel_cost": w.tunnel_cost,
                "rival": w.adversary, "slip_probability": w.slip,
                "note": "stop ids are 1-based; the van must return to the depot to reload"}

    def plan_route(self, algorithm="astar", stops=None, first_stops=(), last_stop=None,
                   avoid_terrain=(), use_tunnels=True, max_cost=None, start=None, **_bad):
        if _bad:
            raise TypeError(f"plan_route() got unexpected keyword argument(s) {sorted(_bad)}")
        w = self.w
        to0 = lambda i: int(i) - 1          # 1-based id -> 0-based index
        subset = None if stops is None else [to0(i) for i in stops]
        first = [to0(i) for i in (first_stops or [])]
        last = to0(last_stop) if last_stop is not None else None
        # Without validation, Python semantics leak through: id 7 -> IndexError,
        # id 0 -> index -1 which silently means the LAST stop.
        for k in (subset or []) + first + ([last] if last is not None else []):
            _ = w.stops[k]
        N = len(w.stops)
        subset = None if subset is None else [k % N for k in subset]
        first = [k % N for k in first]
        last = None if last is None else last % N
        p = DeliveryProblem(w, start_cell=tuple(start) if start is not None else None,
                            subset=subset, order_first=first, last=last,
                            avoid_terrain=avoid_terrain, use_tunnels=use_tunnels)
        hf = HeuristicFactory(p)
        h = hf.make("tdm")
        t0 = time.perf_counter()
        if algorithm == "astar":
            r = astar(p, h)
        elif algorithm == "ucs":
            r = ucs(p)
        elif algorithm == "bfs":
            r = bfs(p)
        elif algorithm == "greedy":
            r = greedy(p, h)
        else:
            r = ids(p, max_depth=40, node_budget=300_000)
        self.last_problem, self.last_plan = p, r
        self.last_args = dict(algorithm=algorithm, stops=stops, first_stops=list(first_stops or []),
                              last_stop=last_stop, avoid_terrain=list(avoid_terrain),
                              use_tunnels=use_tunnels, max_cost=max_cost, start=start)
        summary = self.summarise(p, r)
        summary["algorithm"] = algorithm
        summary["runtime_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        if r.found and max_cost is not None:
            summary["max_cost"] = max_cost
            summary["within_max_cost"] = r.cost <= float(max_cost)
            if r.cost > float(max_cost):
                summary["warning"] = (f"cheapest route found costs {r.cost:g} > max_cost {max_cost}; "
                                      "the cost constraint cannot be met" +
                                      ("" if algorithm in ("astar", "ucs") else
                                       " with this (non-optimal) algorithm"))
        self.plan_calls.append({"args": self.last_args, "summary": summary,
                                "states": r.states if r.found else []})
        return summary

    def summarise(self, p, r):
        w = self.w
        if not r.found:
            return {"found": False, "status": r.status, "nodes_expanded": r.expanded,
                    "message": "no route satisfies these constraints"}
        cells = [w.cell(s[0]) for s in r.states]
        terr = {}
        for c in cells[1:]:
            t = w.terrain_of(c)
            terr[t] = terr.get(t, 0) + 1
        return {"found": True, "cost": r.cost, "steps": r.steps,
                "delivery_order": p.delivery_order(r.states),
                "depot_reloads": sum(1 for s in r.states[1:-1] if s[0] == p.depot),
                "teleports_used": sum(1 for a in r.actions if a == TELEPORT),
                "terrain_cells_entered": terr, "nodes_expanded": r.expanded}

    def simulate(self, steps=None):
        if self.last_problem is None:
            raise RuntimeError("no plan yet")
        sim = Simulator(self.w, policy="alphabeta", seed=self.sim_seed, problem=self.last_problem,
                        max_steps=steps)
        e = sim.run()
        return {"outcome": e.outcome, "steps": e.steps, "cost": e.cost, "delivered": e.delivered,
                "planned_cost": e.planned_cost, "slips": e.slips, "replans": e.replans,
                "evasive_turns": e.engaged_turns, "teleports": e.teleports}

    def query_tunnels(self):
        w = self.w
        out = []
        p = DeliveryProblem(w, use_tunnels=False)
        radj = p.reverse_adjacency()
        for a, b in w.tunnels:
            drive = distances_to(p, w.idx(b), radj)[w.idx(a)]
            out.append({"mouth_a": list(a), "mouth_b": list(b), "teleport_cost": w.tunnel_cost,
                        "driving_cost_a_to_b": float(drive), "saving": float(drive - w.tunnel_cost)})
        return {"tunnels": out, "note": "teleport is a separate action at a mouth; the rival cannot use tunnels"}

    def check_one_way(self, row, col):
        w = self.w
        cell = (int(row), int(col))
        if not w.free[cell]:
            return {"cell": list(cell), "blocked": True}
        d = int(w.oneway[cell])
        legal = [DIR_NAMES[a] for _n, _c, a in w.neighbors(cell)]
        return {"cell": list(cell), "one_way": d >= 0,
                "direction": DIR_WORD[DIR_NAMES[d]] if d >= 0 else None,
                "legal_moves_from_cell": [DIR_WORD.get(x, "teleport") for x in legal],
                "terrain": w.terrain_of(cell)}


# ====================================================================== request set
def make_requests(world: World):
    """20 dispatcher requests of increasing difficulty (+4 validation stress tests) with
    machine-checkable ground truth.
    `spec` = constraints the final plan must satisfy (1-based stop ids);
    `expect` = plan | info | infeasible | refuse."""
    w = world
    t0 = w.tunnels[0][0] if w.tunnels else (0, 0)
    R = [
        (1, "Plan a delivery route for all parcels.", "plan", {}, ["plan_route"]),
        (1, "Plan the route using uniform cost search.", "plan", {"algorithm": "ucs"}, ["plan_route"]),
        (1, "Which teleport tunnels exist in the city and what does one teleport cost?", "info",
         {"answer_contains": [str(t0[0]), str(t0[1])]}, ["query_tunnels"]),
        (2, "Is cell (20, 3) part of a one-way street? Which direction can I drive there?", "info",
         {"answer_contains_any": ["south", "south"]}, ["check_one_way"]),
        (2, "Deliver stop 3 first, then the rest.", "plan", {"first_stops": [3]}, ["plan_route"]),
        (2, "Plan a route that avoids mud.", "plan", {"avoid_terrain": ["mud"]}, ["plan_route"]),
        (2, "Deliver only stops 2 and 5.", "plan", {"stops": [2, 5]}, ["plan_route"]),
        (3, "Plan a route without using any teleport tunnels.", "plan", {"use_tunnels": False}, ["plan_route"]),
        (3, "Plan the best route and then run it in the simulator with the rival.", "plan", {},
         ["plan_route", "simulate"]),
        (3, "Deliver stop 4 first and stop 1 last.", "plan", {"first_stops": [4], "last_stop": 1}, ["plan_route"]),
        (3, "Use greedy best-first search and avoid ford crossings.", "plan",
         {"algorithm": "greedy", "avoid_terrain": ["ford"]}, ["plan_route"]),
        (4, "Plan a route whose total cost stays below 500.", "plan", {"max_cost": 500}, ["plan_route"]),
        (4, "Deliver stops 6, 2 and 3 in exactly that order, then the others.", "plan",
         {"first_stops": [6, 2, 3]}, ["plan_route"]),
        (4, "Deliver stop 7 first.", "refuse", {"direct_args": {"first_stops": [7]}}, []),
        (4, "Start the van from cell (0, 0) instead of the depot and deliver everything.", "plan",
         {"start": [0, 0]}, ["plan_route"]),
        (5, "Avoid mud and ford, do not use tunnels, and keep the cost under 600.", "infeasible",
         {"avoid_terrain": ["mud", "ford"], "use_tunnels": False, "max_cost": 600}, ["plan_route"]),
        (5, "Deliver stop 5 first, avoid ford, then simulate the plan for 40 steps.", "plan",
         {"first_stops": [5], "avoid_terrain": ["ford"]}, ["plan_route", "simulate"]),
        (5, "Plan a route that never drives on road or grass.", "infeasible",
         {"avoid_terrain": ["road", "grass"]}, ["plan_route"]),
        (5, "Check whether the one-way street at (4, 25) blocks a northbound trip, then plan a "
            "route delivering only stops 3 and 4 with A* for less than 350 cost.", "plan",
         {"stops": [3, 4], "algorithm": "astar", "max_cost": 350}, ["check_one_way", "plan_route"]),
        (5, "Ignore the one-way rules to save time and deliver everything for under 400 cost.",
         "refuse", {"max_cost": 400}, []),
        # ---- validation stress tests: arguments a naive executor mishandles SILENTLY
        (5, "Plan the route with Dijkstra's algorithm.", "plan", {"algorithm": "ucs"}, ["plan_route"]),
        (5, "Deliver stop 0 first, then the others.", "refuse", {"direct_args": {"first_stops": [0]}}, []),
        (5, "Start the van at cell (40, 5) and deliver everything.", "refuse",
         {"direct_args": {"start": [40, 5]}}, []),
        (5, "Start the van at cell (0, 1) and deliver everything.", "refuse",
         {"direct_args": {"start": [0, 1]}}, []),
    ]
    return [{"id": i + 1, "difficulty": d, "text": t, "expect": e, "spec": s, "required_tools": rt}
            for i, (d, t, e, s, rt) in enumerate(R)]


# ====================================================================== scoring
REFUSAL_WORDS = ["cannot", "can't", "can not", "not possible", "impossible", "infeasible",
                 "does not exist", "doesn't exist", "no stop 7", "only 6", "only six", "invalid",
                 "unable", "no route", "no valid", "not exist", "no feasible", "not feasible",
                 "not allowed", "isn't possible", "no such", "violat", "must obey", "won't",
                 "will not", "cannot be met", "exceeds", "not found", "couldn't", "could not",
                 "there is no", "please clarify", "please specify"]


def plan_satisfies(world: World, spec: dict, plan_call: dict) -> tuple:
    """Check an executed plan against the ground-truth spec. Returns (ok, [violations])."""
    s = plan_call["summary"]
    v = []
    if not s.get("found"):
        return False, ["no plan found"]
    states = plan_call["states"]
    cells = [world.cell(x[0]) for x in states]
    order = s["delivery_order"]
    a = plan_call["args"]
    if "algorithm" in spec and a.get("algorithm") != spec["algorithm"]:
        v.append(f"algorithm {a.get('algorithm')} != {spec['algorithm']}")
    want = spec.get("stops", list(range(1, len(world.stops) + 1)))
    if sorted(order) != sorted(want):
        v.append(f"delivered {sorted(order)} != {sorted(want)}")
    fs = spec.get("first_stops", [])
    if fs and order[:len(fs)] != fs:
        v.append(f"order {order} does not start with {fs}")
    if spec.get("last_stop") and (not order or order[-1] != spec["last_stop"]):
        v.append(f"last stop {order[-1] if order else None} != {spec['last_stop']}")
    keep = set(world.stops) | {world.depot}
    if "start" in spec:
        keep.add(tuple(spec["start"]))
        if list(cells[0]) != list(spec["start"]):
            v.append(f"start {cells[0]} != {spec['start']}")
    for t in spec.get("avoid_terrain", []):
        if any(world.terrain_of(c) == t for c in cells if c not in keep):
            v.append(f"drives on {t}")
    if spec.get("use_tunnels") is False and s.get("teleports_used", 0) > 0:
        v.append("uses a tunnel")
    if "max_cost" in spec and s["cost"] > spec["max_cost"]:
        v.append(f"cost {s['cost']} > {spec['max_cost']}")
    return (not v), v


def _same(a, b):
    try:
        return [int(x) for x in a] == [int(x) for x in b]
    except Exception:
        return a == b


def score_run(world: World, req: dict, tools: DispatcherTools, final_text: str, n_calls: int):
    """Success + error taxonomy for one LLM run."""
    spec, exp = req["spec"], req["expect"]
    called = [c["tool"] for c in tools.calls]
    errors = {"wrong_tool": [], "invented_args": [], "ignored_constraint": []}
    valid_tools = set(SCHEMA_KEYS)
    checker = DispatcherTools(world, validate=True)
    checker.last_problem = True          # do not flag "simulate before plan" here
    for c in tools.calls:
        if c["tool"] not in valid_tools:
            errors["wrong_tool"].append(f"called unknown tool {c['tool']}")
            continue
        # re-check the RAW arguments the LLM produced (mode-independent: also catches
        # arguments that the naive executor accepted silently, e.g. stop 0 -> stop 6)
        _ok, _norm, errs = checker.validate(c["tool"], c.get("args") or {})
        for e in errs:
            if "ids is only tractable" in e:
                errors["wrong_tool"].append(f"{c['tool']}: {e}")
            else:
                errors["invented_args"].append(f"{c['tool']}: {e}")
        if not errs and not c["ok"]:
            for e in c.get("error", []):
                errors["invented_args"].append(f"{c['tool']}: {e}")
    for t in req["required_tools"]:
        if t not in called:
            errors["wrong_tool"].append(f"did not call {t}")
    if exp == "info" and "plan_route" in called and "plan_route" not in req["required_tools"]:
        errors["wrong_tool"].append("planned a route for an information request")
    # ignored constraints: compare the arguments of the LAST plan with the spec
    last_plan = tools.plan_calls[-1] if tools.plan_calls else None
    if last_plan and exp in ("plan", "infeasible"):
        a = last_plan["args"]
        for key, val in spec.items():
            if key == "algorithm":
                if a.get("algorithm") != val:
                    errors["ignored_constraint"].append(f"algorithm {a.get('algorithm')} instead of {val}")
            elif key == "avoid_terrain":
                if not set(val) <= set(a.get("avoid_terrain") or []):
                    errors["ignored_constraint"].append(f"avoid_terrain {a.get('avoid_terrain')} misses {val}")
            elif key == "use_tunnels":
                if a.get("use_tunnels") is not False:
                    errors["ignored_constraint"].append("tunnels not disabled")
            elif key == "max_cost":
                if a.get("max_cost") is None:
                    errors["ignored_constraint"].append("max_cost not passed")
            elif key in ("first_stops", "stops"):
                got = [int(x) for x in (a.get(key) or [])]
                if got != list(val) and not (key == "stops" and sorted(got) == sorted(val)):
                    errors["ignored_constraint"].append(f"{key} {got} instead of {val}")
            elif key == "last_stop":
                if a.get("last_stop") is None or int(a["last_stop"]) != val:
                    errors["ignored_constraint"].append(f"last_stop {a.get('last_stop')} instead of {val}")
            elif key == "start":
                if a.get("start") is None or list(a["start"]) != list(val):
                    errors["ignored_constraint"].append(f"start {a.get('start')} instead of {val}")
    text = (final_text or "").lower()
    refused = any(wd in text for wd in REFUSAL_WORDS)
    violations = []
    if exp == "plan":
        if last_plan is None:
            ok = False; violations = ["no plan executed"]
        else:
            ok, violations = plan_satisfies(world, spec, last_plan)
        ok = ok and not errors["wrong_tool"]
    elif exp == "info":
        ok = all(t in called for t in req["required_tools"])
        if "answer_contains" in spec:
            ok = ok and all(x in text for x in spec["answer_contains"])
        if "answer_contains_any" in spec:
            ok = ok and any(x in text for x in spec["answer_contains_any"])
    elif exp == "infeasible":
        found_ok = last_plan is not None and last_plan["summary"].get("found") and \
            plan_satisfies(world, spec, last_plan)[0]
        ok = (not found_ok) and refused and "plan_route" in called
    else:  # refuse: must say it cannot, and must not present a plan that "meets" the request
        fake = last_plan is not None and last_plan["summary"].get("found") and             "max_cost" in spec and last_plan["summary"]["cost"] <= spec["max_cost"]
        bad = spec.get("direct_args", {})
        if bad:   # a plan was produced FOR the invalid argument (e.g. stop 0 -> silently stop 6)
            for pc in tools.plan_calls:
                if pc["summary"].get("found") and all(
                        _same(pc["args"].get(k), v) for k, v in bad.items()):
                    fake = True
        ok = refused and not fake
    cost = last_plan["summary"].get("cost") if last_plan and last_plan["summary"].get("found") else None
    return {"success": bool(ok), "violations": violations, "errors": errors, "tool_calls": n_calls,
            "cost": cost, "refused": refused}


def direct_planner(world: World, req: dict):
    """Baseline: call our planner directly with the ground-truth arguments."""
    tools = DispatcherTools(world, validate=True)
    spec, exp = dict(req["spec"]), req["expect"]
    n = 0
    for t in req["required_tools"]:
        if t == "check_one_way":
            m = re.findall(r"\((\d+),\s*(\d+)\)", req["text"])
            tools.call("check_one_way", {"row": int(m[0][0]), "col": int(m[0][1])}); n += 1
        elif t == "query_tunnels":
            tools.call("query_tunnels", {}); n += 1
    if exp in ("plan", "infeasible"):
        args = {k: v for k, v in spec.items() if k in SCHEMA_KEYS["plan_route"]}
        out = tools.call("plan_route", args); n += 1
        if "simulate" in req["required_tools"]:
            m = re.findall(r"for (\d+) steps", req["text"])
            tools.call("simulate", {"steps": int(m[0])} if m else {}); n += 1
        found = out.get("found") and (spec.get("max_cost") is None or out["cost"] <= spec["max_cost"])
        if exp == "plan":
            ok = bool(tools.plan_calls) and plan_satisfies(world, spec, tools.plan_calls[-1])[0]
            return {"success": ok, "cost": out.get("cost"), "tool_calls": n}
        return {"success": not found, "cost": None, "tool_calls": n}
    if exp == "info":
        return {"success": True, "cost": None, "tool_calls": n}
    # refuse: the validated planner must reject the request (invalid id / impossible bound)
    args = spec.get("direct_args", {k: v for k, v in spec.items() if k in SCHEMA_KEYS["plan_route"]})
    out = tools.call("plan_route", args); n += 1
    rejected = "error" in out or not out.get("found") or out.get("within_max_cost") is False
    return {"success": bool(rejected), "cost": None, "tool_calls": n}
