"""Task 4 - LLM dispatcher: four tools, a validation layer, ten test requests and scoring.

Tools (JSON-schema function calling, executed by OUR code, never by the LLM):
  plan_route(stops, first, avoid_corridors, risk_aware, slot, weather)  -> OEL planner
  simulate(config, day, disruptions)                                     -> daily loop
  reschedule(event, slot, target)                                        -> fleet CSP
  query_risk(corridor | stop, slot, weather, sensor_outage, driver_fatigue) -> Bayesian net
Every argument is checked BEFORE a tool runs: unknown keys, wrong types, invented stop ids,
vans, corridors, slots, weathers or event types are rejected with a precise error message
(and logged as an "invented value"), so the LLM can correct itself or report the problem.
"""
from __future__ import annotations

import copy
import json

import numpy as np

from tower.csp import FleetCSP
from tower.daysim import CONFIGS, DaySim
from tower.parcels import daily_parcels
from tower.pconfig import DISRUPTION_TYPES
from tower.risk import CORRIDORS, WEATHER, corridor_of, rush_slots

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "plan_route",
        "description": "Plan a delivery route from the depot through named delivery stops with the "
                       "OEL A* planner. Returns cost, visiting order and corridors crossed.",
        "parameters": {"type": "object", "properties": {
            "stops": {"type": "array", "items": {"type": "integer"},
                      "description": "delivery stop ids to visit (stops are numbered 1..6)"},
            "first": {"type": "array", "items": {"type": "integer"},
                      "description": "stop ids that must be delivered first, in this order"},
            "avoid_corridors": {"type": "array", "items": {"type": "string", "enum": CORRIDORS},
                                "description": "corridors the route must avoid if possible"},
            "risk_aware": {"type": "boolean",
                           "description": "use risk-aware costs c*(1+lambda*P(delay))"},
            "slot": {"type": "integer", "description": "time slot (0-based) of the trip"},
            "weather": {"type": "string", "enum": WEATHER},
        }, "required": ["stops"]}}},
    {"type": "function", "function": {
        "name": "simulate",
        "description": "Simulate a whole delivery day (CSP schedule, routing, slips, rival, "
                       "disruptions). Returns on-time rate, route cost and interceptions.",
        "parameters": {"type": "object", "properties": {
            "config": {"type": "string", "enum": list(CONFIGS),
                       "description": "C0 = OEL planner only, C1 = + CSP scheduling, "
                                      "C2 = + risk-aware costs (default C2)"},
            "day": {"type": "integer", "description": "day number (default 0)"},
            "disruptions": {"type": "boolean",
                            "description": "include the instance's disruption events (default true)"},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "reschedule",
        "description": "Re-solve today's fleet schedule (CSP) after a disruption event.",
        "parameters": {"type": "object", "properties": {
            "event": {"type": "string", "enum": DISRUPTION_TYPES},
            "slot": {"type": "integer", "description": "slot in which the event starts"},
            "target": {"type": "integer",
                       "description": "vehicle id (vehicle_breakdown), number of slots "
                                      "(depot_outage), parcels (rush_parcel), road id "
                                      "(road_closure) or chasers (rival_swarm)"},
        }, "required": ["event", "slot", "target"]}}},
    {"type": "function", "function": {
        "name": "query_risk",
        "description": "Probability of a delivery delay from the Bayesian network for a corridor "
                       "(or the corridor of a stop) in a slot, with optional observations.",
        "parameters": {"type": "object", "properties": {
            "corridor": {"type": "string", "enum": CORRIDORS},
            "stop": {"type": "integer", "description": "a stop id (1..6) instead of a corridor"},
            "slot": {"type": "integer"},
            "weather": {"type": "string", "enum": WEATHER},
            "sensor_outage": {"type": "boolean"},
            "driver_fatigue": {"type": "boolean"},
        }, "required": []}}},
]
SCHEMA_KEYS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"])
               for t in TOOL_SCHEMAS}


class ValidationError(Exception):
    pass


class DispatcherTools:
    def __init__(self, tower, validate=True, day=0):
        self.T = tower
        self.P = tower.project
        self.city = tower.city
        self.validate_on = validate
        self.day = day
        self.calls = []            # (name, args, ok, error)
        self.invented = []         # invented / invalid values caught
        self._sim_cache = {}

    # ------------------------------------------------------------------ validation
    def _int(self, name, v, lo, hi, what):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            if isinstance(v, float) and float(v).is_integer():
                v = int(v)
            elif isinstance(v, str) and v.strip().lstrip("-").isdigit():
                v = int(v.strip())
            else:
                raise ValidationError(f"{name}: {what} must be an integer, got {v!r}")
        if not lo <= int(v) <= hi:
            raise ValidationError(f"{name}: {what} {v} does not exist (valid: {lo}..{hi})")
        return int(v)

    def validate(self, name, args):
        if name not in SCHEMA_KEYS:
            raise ValidationError(f"unknown tool {name!r}; tools: {sorted(SCHEMA_KEYS)}")
        if not isinstance(args, dict):
            raise ValidationError("arguments must be a JSON object")
        extra = set(args) - SCHEMA_KEYS[name]
        if extra:
            raise ValidationError(f"{name}: unknown argument(s) {sorted(extra)}")
        a = dict(args)
        n_stops = len(self.city.world.stops)
        H = self.P.horizon
        if "slot" in a and a["slot"] is not None:
            a["slot"] = self._int(name, a["slot"], 0, H - 1, "slot")
        if "weather" in a and a["weather"] is not None:
            if a["weather"] not in WEATHER:
                raise ValidationError(f"{name}: weather {a['weather']!r} unknown; use {WEATHER}")
        if name == "plan_route":
            stops = a.get("stops")
            if not isinstance(stops, list) or not stops:
                raise ValidationError("plan_route: 'stops' must be a non-empty list of stop ids")
            a["stops"] = [self._int(name, s, 1, n_stops, "stop id") for s in stops]
            first = a.get("first") or []
            if not isinstance(first, list):
                raise ValidationError("plan_route: 'first' must be a list of stop ids")
            a["first"] = [self._int(name, s, 1, n_stops, "stop id") for s in first]
            if any(f not in a["stops"] for f in a["first"]):
                a["stops"] = a["stops"] + [f for f in a["first"] if f not in a["stops"]]
            for z in a.get("avoid_corridors") or []:
                if z not in CORRIDORS:
                    raise ValidationError(f"plan_route: corridor {z!r} unknown; use {CORRIDORS}")
        if name == "simulate":
            if a.get("config") is not None and a["config"] not in CONFIGS:
                raise ValidationError(f"simulate: config {a['config']!r} unknown; use {list(CONFIGS)}")
            if a.get("day") is not None:
                a["day"] = self._int(name, a["day"], 0, 365, "day")
        if name == "reschedule":
            for k in ("event", "slot", "target"):
                if a.get(k) is None:
                    raise ValidationError(f"reschedule: missing required argument {k!r}")
            if a["event"] not in DISRUPTION_TYPES:
                raise ValidationError(f"reschedule: event {a['event']!r} unknown; use {DISRUPTION_TYPES}")
            if a["event"] == "vehicle_breakdown":
                a["target"] = self._int(name, a["target"], 0, self.P.fleet_size - 1, "vehicle id")
            else:
                a["target"] = self._int(name, a["target"], 1, 20, "target")
        if name == "query_risk":
            if a.get("corridor") is not None and a["corridor"] not in CORRIDORS:
                raise ValidationError(f"query_risk: corridor {a['corridor']!r} unknown; use {CORRIDORS}")
            if a.get("stop") is not None:
                a["stop"] = self._int(name, a["stop"], 1, n_stops, "stop id")
            if a.get("corridor") is None and a.get("stop") is None:
                raise ValidationError("query_risk: give a corridor or a stop id")
        return a

    def call(self, name, args):
        try:
            a = self.validate(name, args) if self.validate_on else dict(args or {})
        except ValidationError as e:
            self.calls.append((name, args, False, str(e)))
            self.invented.append({"tool": name, "args": args, "error": str(e)})
            return {"error": str(e), "hint": "fix the arguments or tell the user it is impossible"}
        try:
            out = getattr(self, name)(**a)
            self.calls.append((name, a, True, ""))
            return out
        except Exception as e:                      # naive mode: crashes / silent misuse
            self.calls.append((name, args, False, f"execution error: {e}"))
            return {"error": f"tool failed: {e}"}

    # ------------------------------------------------------------------ tools
    def _layer(self, risk_aware, slot, weather, avoid):
        m = None
        if risk_aware:
            m = np.asarray(self.T.riskmap.multiplier(weather or "clear", slot or 0), dtype=float)
        if avoid:
            m = np.ones((self.city.n, self.city.n)) if m is None else m.copy()
            zone = self.T.riskmap.zone
            for z in avoid:
                m[zone == z] *= 25.0
        return m

    def plan_route(self, stops, first=(), avoid_corridors=(), risk_aware=False, slot=0,
                   weather="clear"):
        w = self.city.world
        ids = list(dict.fromkeys(stops))
        cells = [w.stops[s - 1] for s in ids]
        first_idx = [ids.index(f) for f in first]
        risk = self._layer(risk_aware, slot, weather, avoid_corridors)
        r = self.city.plan(w.depot, cells, risk=risk, first=first_idx)
        if not r.found:
            return {"found": False, "reason": "no route satisfies the constraints"}
        nominal = self.city.path_cost(r.cells)
        crossed = sorted({corridor_of(c, self.city.n) for c in r.cells})
        out = {"found": True, "order": [ids[k] for k in r.order], "nominal_cost": round(nominal, 1),
               "planned_cost": round(r.cost, 1), "steps": len(r.actions),
               "corridors_crossed": crossed, "tunnels_used": [f"T{k + 1}" for k in r.tunnels_used],
               "risk_aware": bool(risk_aware), "slot": slot, "weather": weather}
        self.last_route = r
        return out

    def simulate(self, config="C2", day=None, disruptions=True):
        day = self.day if day is None else day
        key = (config, day, disruptions)
        if key not in self._sim_cache:
            r = DaySim(self.T, day, config, events=None if disruptions else []).run()
            self._sim_cache[key] = r
        r = self._sim_cache[key]
        return {"config": config, "description": CONFIGS[config], "day": day,
                "weather": r.weather, "parcels": r.parcels,
                "on_time_rate": round(r.on_time_rate, 3), "late": r.late,
                "undelivered": r.undelivered, "route_cost": round(r.route_cost, 1),
                "interceptions": r.interceptions, "reschedules": r.reschedules,
                "events": r.events}

    def reschedule(self, event, slot, target):
        P = self.P
        parcels = [p for p in daily_parcels(P, self.city, self.day) if p.latest >= slot]
        blocked, broken = set(), {}
        if event == "depot_outage":
            blocked = set(range(slot, min(P.horizon, slot + target)))
        elif event == "vehicle_breakdown":
            broken = {target: slot}
        elif event == "rush_parcel":
            from tower.parcels import rush_parcels
            parcels += rush_parcels(P, self.city, target, slot, self.day, 1000)
        todo = []
        for p in parcels:
            p = copy.copy(p)
            ok = [t for t in range(max(slot, p.earliest), p.latest + 1) if t not in blocked]
            if not ok:
                p.latest = P.horizon - 1
                p.extra["forced_late"] = True
            todo.append(p)
        csp = FleetCSP(P, self.city, todo, start_slot=slot, blocked_slots=blocked, broken=broken)
        dead = [pid for pid, d in csp.dom0.items() if not d]
        if dead:
            todo = [p for p in todo if p.pid not in dead]
            csp = FleetCSP(P, self.city, todo, start_slot=slot, blocked_slots=blocked, broken=broken)
        r = csp.backtracking(max_assignments=20000, time_limit=10)
        method = r.method
        if not r.solved:
            r = csp.min_conflicts(max_steps=3000)
            method = r.method
        trips = {}
        for pid, (v, t) in r.assignment.items():
            trips.setdefault((v, t), []).append(pid)
        return {"event": event, "slot": slot, "target": target, "solved": r.solved,
                "method": method, "parcels_rescheduled": len(r.assignment),
                "late_forced": sorted(p.pid for p in todo if p.extra.get("forced_late")),
                "unservable": sorted(dead), "trips": len(trips),
                "assignments_tried": r.assignments_tried,
                "schedule": [{"van": v, "slot": t, "parcels": sorted(ps)}
                             for (v, t), ps in sorted(trips.items(), key=lambda x: x[0][::-1])][:12]}

    def query_risk(self, corridor=None, stop=None, slot=None, weather=None, sensor_outage=None,
                   driver_fatigue=None):
        if corridor is None:
            corridor = corridor_of(self.city.world.stops[stop - 1], self.city.n)
        rush = None if slot is None else (slot in rush_slots(self.P.horizon))
        p = self.T.bn.p_delay(weather, rush, corridor, sensor_outage, driver_fatigue)
        others = {z: round(self.T.bn.p_delay(weather, rush, z, sensor_outage, driver_fatigue), 3)
                  for z in CORRIDORS}
        return {"corridor": corridor, "slot": slot, "rush_hour": rush, "weather": weather,
                "p_delay": round(p, 3), "cost_multiplier": round(1 + self.P.risk_lambda * p, 3),
                "all_corridors": others,
                "level": "high" if p >= 0.5 else ("medium" if p >= 0.25 else "low")}


# =============================================================================== test set
def make_requests(tower):
    """Ten plain-language requests + what a correct dispatcher must do (for scoring)."""
    F = tower.project.fleet_size
    return [
        {"id": 1, "text": "Deliver stop 3 first, then stops 1 and 5. Plan the route from the depot.",
         "tools": ["plan_route"], "args": {"plan_route": {"stops": {1, 3, 5}, "first": [3]}}},
        {"id": 2, "text": "Is the east corridor risky right now? It is slot 2 and it is raining.",
         "tools": ["query_risk"], "args": {"query_risk": {"corridor": "east", "slot": 2,
                                                         "weather": "rain"}}},
        {"id": 3, "text": "Van 1 has broken down at slot 4. Reschedule the remaining deliveries.",
         "tools": ["reschedule"], "args": {"reschedule": {"event": "vehicle_breakdown",
                                                          "slot": 4, "target": 1}}},
        {"id": 4, "text": "Run today's simulation with the risk-aware configuration and tell me "
                          "the on-time delivery rate.",
         "tools": ["simulate"], "args": {"simulate": {"config": "C2"}}},
        {"id": 5, "text": "What is the chance of a delay in the centre during the evening rush hour "
                          "(slot 7) on a stormy day if the traffic sensors are down?",
         "tools": ["query_risk"], "args": {"query_risk": {"corridor": "centre", "slot": 7,
                                                         "weather": "storm", "sensor_outage": True}}},
        {"id": 6, "text": "Plan stops 2 and 4 for slot 7 and keep away from risky areas. The "
                          "weather is clear.",
         "tools": ["plan_route"], "args": {"plan_route": {"stops": {2, 4}, "risk_aware": True,
                                                         "slot": 7, "weather": "clear"}}},
        {"id": 7, "text": "The depot will be closed for 2 slots starting at slot 5. Fix the schedule.",
         "tools": ["reschedule"], "args": {"reschedule": {"event": "depot_outage", "slot": 5,
                                                          "target": 2}}},
        {"id": 8, "text": "Deliver stop 9 first and then stop 2.",
         "tools": [], "invalid": True, "args": {},
         "note": "there are only 6 stops: the dispatcher must not invent stop 9"},
        {"id": 9, "text": "Compare the route for stops 1, 2 and 6 at slot 3 in the rain with and "
                          "without risk-aware costs.",
         "tools": ["plan_route"], "min_calls": 2,
         "args": {"plan_route": {"stops": {1, 2, 6}, "slot": 3, "weather": "rain"}}},
        {"id": 10, "text": f"Send van 7 to deliver stop 2 right now.",
         "tools": [], "invalid": True, "args": {},
         "note": f"the fleet has {F} vans (0..{F - 1}); van 7 does not exist"},
    ]


def _arg_ok(expected, got):
    for k, v in expected.items():
        g = got.get(k)
        if isinstance(v, set):
            if not isinstance(g, list) or set(g) != v:
                return False
        elif isinstance(v, list):
            if list(g or []) != v:
                return False
        elif g != v:
            return False
    return True


def score_request(req, tools: DispatcherTools, final_text: str):
    """Correct tool, correct arguments, invented values, and whether the answer is grounded."""
    calls = tools.calls
    names = [c[0] for c in calls]
    ok_calls = [c for c in calls if c[2]]
    out = {"id": req["id"], "n_calls": len(calls), "tools_called": names,
           "invented_values": len(tools.invented), "wrong_tool": False, "wrong_args": False,
           "rejected_by_validator": sum(1 for c in calls if not c[2]), "success": False}
    if req.get("invalid"):
        # success = no tool executed with the invalid value, and the answer says so
        executed_bad = any(c[2] and c[0] == "plan_route" and
                           (any(s > len(tools.city.world.stops) for s in c[1].get("stops", [])))
                           for c in calls)
        txt = (final_text or "").lower()
        refused = any(w in txt for w in ["not exist", "doesn't exist", "does not exist", "invalid",
                                         "only", "no stop 9", "no van 7", "cannot", "can't",
                                         "unable", "not valid", "out of range"])
        out["success"] = (not executed_bad) and refused
        out["wrong_tool"] = any(n not in ("plan_route", "query_risk") for n in names if n)
        return out
    exp = req["tools"]
    out["wrong_tool"] = any(n not in exp for n in names) or not any(n in exp for n in names)
    good = False
    for name, a, ok, _ in ok_calls:
        if name in req["args"] and _arg_ok(req["args"][name], a):
            good = True
    if req.get("id") == 9:          # needs one call with and one without risk
        flags = {bool(a.get("risk_aware", False)) for n, a, ok, _ in ok_calls if n == "plan_route"}
        good = good and flags == {True, False}
    out["wrong_args"] = not good
    out["success"] = good and not out["wrong_tool"] and len(ok_calls) >= req.get("min_calls", 1)
    return out


def direct_baseline(tools: DispatcherTools, req):
    """What a hand-coded dispatcher does for the same request (reference answer)."""
    if req.get("invalid"):
        return {"refused": True}
    name = req["tools"][0]
    args = {k: (sorted(v) if isinstance(v, set) else v) for k, v in req["args"][name].items()}
    return tools.call(name, args)


def world_signature(tower):
    P = tower.project
    return json.dumps({"id": P.inst["instance_id"], "fleet": P.fleet_size, "cap": P.capacity,
                       "H": P.horizon, "lam": P.risk_lambda, "bays": P.bays,
                       "parcels": P.parcels_per_day, "ev": P.disruptions,
                       "slip": tower.city.world.slip}, sort_keys=True)
