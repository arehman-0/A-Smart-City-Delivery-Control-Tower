"""Task 4 - The control tower's daily simulation loop.

For each simulated day:
  1. SCHEDULE   C0: the OEL planner only - parcels split among capable vans, cost-optimal
                    OEL tours cut into trips of C parcels, blind to time windows, no rescheduling
                C1/C2: the fleet CSP (backtracking + MRV + FC + LCV; min-conflicts as fallback)
  2. ROUTE      every trip is routed with plan(start, goals) - C2 with risk-aware costs
                c * (1 + lambda * P(delay)) from the Bayesian network for the current slot
  3. MOVE       vans move cell by cell in continuous time; a move takes cost * the true traffic
                ratio of the ground-truth RiskWorld; moves slip with p = 0.16 (-> replan);
                chasers hunt the vans (Task 1 game search; 4 chasers during a rival swarm);
                a van within the engage radius of a chaser decides with Alpha-Beta
  4. DISRUPT    at the instance's disruption slots the system schedules again (C1/C2)
Metrics: on-time delivery rate, total route cost, rival interceptions (+ late, undelivered).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from tower.csp import FleetCSP
from tower.parcels import daily_parcels, rush_parcels
from tower.pconfig import experiment_seed
from tower.risk import RiskWorld, corridor_grid
from tower.rival import WAIT, RivalGame, VanEval, Weights, ChaserEval, apply, manhattan
from src.world import PERP, TELEPORT

CONFIGS = {"C0": "OEL planner only (static tours, no CSP)",
           "C1": "C0 + CSP scheduling",
           "C2": "C1 + risk-aware costs"}


@dataclass
class DayResult:
    day: int
    config: str
    weather: str = ""
    parcels: int = 0
    on_time: int = 0
    late: int = 0
    undelivered: int = 0
    early: int = 0
    route_cost: float = 0.0          # time actually spent driving (cost units, incl. delays)
    nominal_cost: float = 0.0        # same moves at plain terrain cost
    interceptions: int = 0
    slips: int = 0
    replans: int = 0
    reschedules: int = 0
    engaged_moves: int = 0
    csp_assignments: int = 0
    csp_time_s: float = 0.0
    sim_time_s: float = 0.0
    events: list = field(default_factory=list)
    log: list = field(default_factory=list)
    deliveries: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    schedule: list = field(default_factory=list)
    timeline: list = field(default_factory=list)      # (time, message) for the animation

    @property
    def on_time_rate(self):
        return self.on_time / max(1, self.parcels)


class Van:
    def __init__(self, vid, depot, battery):
        self.id = vid
        self.cell = depot
        self.busy_until = 0.0
        self.route = []            # remaining actions
        self.cells = []            # planned cells (for drawing)
        self.load = []             # parcel ids on board
        self.trip_slot = None
        self.battery = battery
        self.broken = False
        self.charging_until = -1.0
        self.slots_driven = []     # slots in which a trip started
        self.dirty = False
        self.trail = []
        self.best_d = {}
        self.stall = 0
        self.ignore_until = -1             # after a long stand-off: accept the risk briefly
        self.engaged_run = 0


class DaySim:
    def __init__(self, tower, day=0, config="C2", events=None, seed=None, record=False,
                 weights=None, weather=None, parcels=None, n_chasers=1, dynamic=True):
        self.T = tower
        self.P = tower.project
        self.city = tower.city
        self.w = self.city.world
        self.day = day
        self.config = config
        s = self.P.settings
        self.L = s.slot_length
        self.H = self.P.horizon
        self.events = list(self.P.disruptions if events is None else events)
        seed = experiment_seed(f"daysim{day}") if seed is None else seed
        self.rng = np.random.default_rng(seed)            # slips, chasers
        self.rw = RiskWorld(self.H, self.P.fleet_size, seed=experiment_seed(f"risk{day}"),
                            weather=weather)
        self.zone = corridor_grid(self.w.n)
        self.parcels = {p.pid: p for p in (parcels if parcels is not None
                                           else daily_parcels(self.P, self.city, day))}
        self.record = record
        self.dynamic = dynamic
        self.weights = weights or tower.weights
        self.res = DayResult(day, config, self.rw.weather, len(self.parcels))
        self.vans = [Van(v, self.w.depot, s.battery_capacity) for v in range(self.P.fleet_size)]
        self.pending = set(self.parcels)          # not yet loaded
        self.delivered = {}
        self.blocked = set()                      # depot-outage slots
        self.broken = {}
        self.plan = {}                            # (v, t) -> [pids]
        self.closures = []                        # closed cells (road_closure)
        self.n_chasers = n_chasers
        self.chasers = [self._spawn_chaser() for _ in range(n_chasers)]
        self.chaser_busy = [0.0] * n_chasers
        self.swarm_until = -1
        self.eval = VanEval(self.city, self.weights)
        self.bold = Weights(**{**self.weights.__dict__, "progress": self.weights.progress * 3.0})
        self.game = RivalGame(self.city, self.eval, window=s.game_window)
        self.chaser_game = RivalGame(self.city, ChaserEval(), window=2 * s.rival_sense_radius + 1)
        self.chaser_period = 5.0
        self.bay_use = {}                         # slot -> #vans charging

    # ------------------------------------------------------------------ helpers
    def slot_of(self, T):
        return min(self.H - 1, int(T // self.L))

    def _spawn_chaser(self, away_from=None):
        cand = [c for c in self.city.free_cells
                if manhattan(c, self.w.depot) >= 10 and c not in self.closures]
        if away_from is not None:
            far = [c for c in cand if manhattan(c, away_from) >= 12]
            cand = far or cand
        return cand[int(self.rng.integers(len(cand)))]

    def risk_layer(self, slot):
        """Cost multipliers used by the planner: C2 = BN risk; closures always."""
        m = None
        if self.config == "C2":
            m = np.asarray(self.T.riskmap.multiplier(self.rw.weather, slot), dtype=float)
        if self.closures:
            m = np.ones((self.w.n, self.w.n)) if m is None else m.copy()
            for c in self.closures:
                m[c] = 1e4
        return m

    def _log(self, T, msg):
        self.res.log.append(f"[slot {self.slot_of(T)} | t={T:.0f}] {msg}")
        self.res.timeline.append((float(T), msg))

    # ------------------------------------------------------------------ scheduling
    def schedule(self, start_slot, T, reason="initial", avoid_slot=None):
        """C1/C2: (re)solve the CSP for every parcel not yet loaded."""
        if self.config == "C0":
            return
        todo = [copy.copy(self.parcels[p]) for p in self.pending]
        if not todo:
            self.plan = {}
            return
        # state of the fleet now: vans still out cannot start a trip in this slot; the
        # battery of each van = its current run of consecutive driven slots
        unavail = {v.id: ({start_slot} if (v.load or v.route) else set()) for v in self.vans}
        battery = {v.id: self._current_run(v, start_slot) for v in self.vans}
        # parcels whose window is already impossible may still be delivered (late)
        open_slots = [t for t in range(start_slot, self.H) if t not in self.blocked]
        for p in todo:
            if not any(p.earliest <= t <= p.latest for t in open_slots):
                p.latest = self.H - 1
                p.earliest = min(p.earliest, self.H - 1)
                p.extra["forced_late"] = True
        t0 = time.perf_counter()
        sol, csp = None, None
        tries = []
        if avoid_slot is not None:               # rival swarm: keep vans out of that slot
            tries.append(self.blocked | {avoid_slot})
        tries.append(self.blocked)
        for blocked in tries:
            csp = FleetCSP(self.P, self.city, todo, start_slot=start_slot, blocked_slots=blocked,
                           broken=self.broken, unavailable=unavail, battery_slots=battery)
            # a parcel no van can serve any more (e.g. its only capable van broke down) is
            # set aside instead of making the whole problem unsatisfiable
            dead = [pid for pid, d in csp.dom0.items() if not d]
            if dead:
                keep = [p for p in todo if p.pid not in dead]
                csp = FleetCSP(self.P, self.city, keep, start_slot=start_slot,
                               blocked_slots=blocked, broken=self.broken, unavailable=unavail,
                               battery_slots=battery)
            if not csp.ids:
                sol = None
                break
            r = csp.backtracking(max_assignments=20_000, time_limit=10)
            self.res.csp_assignments += r.assignments_tried
            if not r.solved:
                r = csp.min_conflicts(max_steps=3000, time_limit=10, restarts=2)
                self.res.csp_assignments += r.assignments_tried
            if r.solved or (blocked is tries[-1] and r.assignment):
                sol = r
                if dead:
                    self._log(T, f"parcels {dead} cannot be served by any van any more")
                break
        if sol is None:
            sol = type("S", (), {"assignment": {}, "solved": False})()
        self.res.csp_time_s += time.perf_counter() - t0
        self.plan = {}
        for pid, val in sol.assignment.items():
            self.plan.setdefault(val, []).append(pid)
        if reason != "initial":
            self.res.reschedules += 1
        self._log(T, f"CSP schedule ({reason}): {len(self.plan)} trips, "
                     f"{len(todo)} parcels, solved={sol.solved}")
        if reason == "initial":
            self.res.schedule = [{"vehicle": v, "slot": t, "parcels": sorted(ps)}
                                 for (v, t), ps in sorted(self.plan.items(), key=lambda x: x[0][::-1])]

    def _current_run(self, v, start_slot):
        """Consecutive driven slots ending just before `start_slot` (battery model of rule e)."""
        run, s = 0, start_slot - 1
        driven = set(v.slots_driven)
        while s >= 0 and s in driven:
            run += 1
            s -= 1
        if v.charging_until >= start_slot * self.L:
            run = 0
        return run

    def c0_plan(self):
        """C0 = the OEL planner only: parcels are split once among the vans that may carry
        them (round robin over capable vans), each van's parcels are put in the order of
        the OEL A* tour (cost-optimal, blind to time windows) and cut into trips of C
        parcels (the OEL van-capacity twist: reload at the depot).  No rescheduling."""
        share = {v.id: [] for v in self.vans}
        rr = 0
        for pid in sorted(self.parcels):
            p = self.parcels[pid]
            capable = [v for v in range(len(self.vans)) if p.cls in self.P.capabilities[v]]
            v = capable[rr % len(capable)]
            rr += 1
            share[v].append(pid)
        self.c0_queue = {}
        for vid, pids in share.items():
            order = self._oel_order(pids)
            C = self.P.capacity
            self.c0_queue[vid] = [order[i:i + C] for i in range(0, len(order), C)]
        self.res.schedule = [{"vehicle": vid, "trip": k, "parcels": trip}
                             for vid, q in self.c0_queue.items() for k, trip in enumerate(q)]

    def _oel_order(self, pids):
        """Visiting order of the OEL planner (A* + h_TDM) over the van's parcels; very long
        lists are planned in blocks of 8 to keep the exact search small."""
        order, cur, left = [], self.w.depot, list(pids)
        while left:
            block = sorted(left, key=lambda p: self.city.cost(cur, self.parcels[p].cell))[:8]
            r = self.city.plan(cur, [self.parcels[p].cell for p in block])
            seq = [block[k] for k in r.order] if r.found else block
            order += seq
            left = [p for p in left if p not in seq]
            cur = self.parcels[seq[-1]].cell
        return order

    def c0_trips(self, slot, T):
        trips = {}
        for v in self.vans:
            q = self.c0_queue.get(v.id, [])
            while q and not any(p in self.pending for p in q[0]):
                q.pop(0)
            if q and self._can_depart(v, slot, T):
                trips[v.id] = [p for p in q.pop(0) if p in self.pending]
        return trips

    # ------------------------------------------------------------------ trips
    def _can_depart(self, v, slot, T):
        return (not v.broken and not v.route and not v.load and v.cell == self.w.depot
                and T >= v.busy_until and T >= v.charging_until and slot not in self.blocked)

    def _needs_charge(self, v, upcoming_cost):
        return v.battery < upcoming_cost + 50

    def start_trip(self, v, pids, slot, T):
        cells = [self.parcels[p].cell for p in pids]
        est = self.city.trip(cells).cost
        if self._needs_charge(v, est):
            self.start_charge(v, slot, T)
            if v.charging_until > T:
                return False
        route = self.city.trip(cells, risk=self.risk_layer(slot))
        if not route.found:
            self._log(T, f"V{v.id}: no route for {pids}")
            return False
        v.route = list(route.actions)
        v.cells = list(route.cells)
        v.load = list(pids)
        v.trip_slot = slot
        v.slots_driven.append(slot)
        for p in pids:
            self.pending.discard(p)
        self._log(T, f"V{v.id} departs with {pids} (trip cost {route.cost:.0f})")
        return True

    def start_charge(self, v, slot, T):
        if slot in self.blocked:
            return
        if self.bay_use.get(slot, 0) >= self.P.bays:
            return
        self.bay_use[slot] = self.bay_use.get(slot, 0) + 1
        v.charging_until = (slot + 1) * self.L
        v.battery = self.P.settings.battery_capacity
        self._log(T, f"V{v.id} charges in a bay during slot {slot}")

    def replan(self, v, slot):
        remaining = [self.parcels[p].cell for p in v.load]
        risk = self.risk_layer(slot)
        if remaining:
            r = self.city.plan(v.cell, remaining, risk=risk)
            back = self.city.plan(r.cells[-1], [self.w.depot], risk=risk) if r.found else None
            if not r.found or not back.found:
                return False
            v.route = r.actions + back.actions
            v.cells = r.cells + back.cells[1:]
        else:
            back = self.city.plan(v.cell, [self.w.depot], risk=risk)
            if not back.found:
                return False
            v.route = list(back.actions)
            v.cells = list(back.cells)
        self.res.replans += 1
        v.dirty = False
        return True

    # ------------------------------------------------------------------ disruptions
    def apply_event(self, ev, T):
        slot, kind, target = ev["slot"], ev["type"], ev["target"]
        self.res.events.append(f"slot {slot}: {kind} ({target})")
        self._log(T, f"DISRUPTION {kind} target={target}")
        avoid = None
        if kind == "rival_swarm":
            k = int(target)
            for _ in range(max(0, k - len(self.chasers))):
                self.chasers.append(self._spawn_chaser())
                self.chaser_busy.append(T)
            self.swarm_until = (slot + 1) * self.L
            avoid = slot
        elif kind == "depot_outage":
            for s in range(slot, min(self.H, slot + int(target))):
                self.blocked.add(s)
        elif kind == "vehicle_breakdown":
            v = self.vans[int(target) % len(self.vans)]
            v.broken = True
            self.broken[v.id] = slot
            if v.load:                          # limps back; its parcels return to the pool
                for p in v.load:
                    self.pending.add(p)
                v.load = []
                self.replan(v, slot)
        elif kind == "rush_parcel":
            new = rush_parcels(self.P, self.city, int(target), slot, self.day,
                               first_id=max(self.parcels) + 1)
            for p in new:
                self.parcels[p.pid] = p
                self.pending.add(p.pid)
            self.res.parcels += len(new)
        elif kind == "road_closure":
            segs = self.w.oneway_segments or []
            if segs:
                seg = segs[int(target) % len(segs)]
                self.closures = [tuple(c) for c in seg["cells"]]
            for v in self.vans:
                if v.route:
                    self.replan(v, slot)
        if self.config != "C0":
            self.schedule(slot, T, reason=kind, avoid_slot=avoid)

    # ------------------------------------------------------------------ moves
    def van_move(self, v, T):
        slot = self.slot_of(T)
        if v.dirty and not self.replan(v, slot):
            return
        if not v.route:
            return
        near = min(self.chasers, key=lambda c: manhattan(c, v.cell)) if self.chasers else None
        s = self.P.settings
        act = v.route[0]
        engaged = (near is not None and v.cell != self.w.depot and T >= v.ignore_until
                   and manhattan(near, v.cell) <= s.engage_radius)
        v.engaged_run = v.engaged_run + 1 if engaged else 0
        if v.engaged_run > 60:                   # endless stand-off: drive on for a while
            v.ignore_until = T + 60.0
            v.engaged_run = 0
            engaged = False
        if engaged:
            targets = [self.parcels[p].cell for p in v.load] + [self.w.depot]
            others = [c for c in self.chasers if c != near]
            self.eval.set_targets(targets)
            # stalemate breaker (Task 1 / OEL): no progress for 12 moves -> progress x3
            d_now = self.eval.target_maps[0][self.w.idx(v.cell)]
            if d_now < v.best_d.get(targets[0], float("inf")) - 1e-9:
                v.best_d[targets[0]], v.stall = d_now, 0
            else:
                v.stall += 1
            self.eval.weights = self.bold if v.stall >= 12 else self.weights
            self.game.blocked = set(others)
            act, _val, _n = self.game.decide_van(v.cell, near, v.battery, targets,
                                                 s.agent_depth, algorithm="alphabeta")
            self.res.engaged_moves += 1
            if act != v.route[0]:
                v.dirty = True
        # stochastic execution (OEL slip model)
        if act == WAIT:
            new, base, slipped = v.cell, 1.0, False
        else:
            new, base, slipped = self._step(v.cell, act)
        z = self.zone[new]
        ratio = self.rw.ratio(v.id, slot, z, noise=False) if act != WAIT else 1.0
        dt = base * ratio
        if new in self.closures:
            dt += 30.0
        v.busy_until = T + dt
        v.battery -= base
        self.res.route_cost += dt
        self.res.nominal_cost += base
        if slipped:
            self.res.slips += 1
            v.dirty = True
        elif not v.dirty:
            v.route.pop(0)
        v.cell = new
        if self.record:
            v.trail.append(new)
        # deliveries
        for p in list(v.load):
            if self.parcels[p].cell == new:
                v.load.remove(p)
                self.deliver(p, v, T + dt)
        if not v.load and new == self.w.depot and not v.dirty:
            v.route = []
            v.cells = []
            v.trip_slot = None
        if v.battery <= 0 and new != self.w.depot:
            self._log(T, f"V{v.id} battery empty - towed")
            v.busy_until += 200
            v.battery = self.P.settings.battery_capacity * 0.3

    def _step(self, cell, act):
        w = self.w
        if act != TELEPORT and self.rng.random() < w.slip:
            sact = PERP[act][int(self.rng.integers(2))]
            tgt = w.move_target(cell, sact)
            if tgt is None:
                return cell, float(w.cost_map[cell]), True
            return tgt, float(w.cost_map[tgt]), True
        tgt = w.move_target(cell, act)
        if tgt is None:
            return cell, float(w.cost_map[cell]), False
        return tgt, (w.tunnel_cost if act == TELEPORT else float(w.cost_map[tgt])), False

    def deliver(self, pid, v, t_arr):
        p = self.parcels[pid]
        lo, hi = p.earliest * self.L, (p.latest + 1) * self.L
        status = "on_time" if lo <= t_arr <= hi else ("early" if t_arr < lo else "late")
        if p.extra.get("forced_late") and status == "on_time":
            status = "on_time"
        self.delivered[pid] = (t_arr, status, v.id)
        self.res.deliveries.append({"parcel": pid, "van": v.id, "time": round(t_arr, 1),
                                    "slot": self.slot_of(t_arr), "status": status})

    def chaser_moves(self, T):
        """Chasers drive like vans: a move takes the terrain cost of the cell entered times the
        traffic congestion of its corridor (no slips, no tunnels, never into the depot)."""
        s = self.P.settings
        new = []
        slot = self.slot_of(T)
        for i, ch in enumerate(self.chasers):
            if T < self.chaser_busy[i]:
                new.append(ch)
                continue
            targets = [v for v in self.vans if v.cell != self.w.depot and not v.broken]
            vt = min(targets, key=lambda v: manhattan(v.cell, ch)) if targets else None
            if vt is not None and manhattan(vt.cell, ch) <= s.rival_sense_radius:
                act, _v, _n = self.chaser_game.decide_chaser(vt.cell, ch, vt.battery, [self.w.depot],
                                                             self.w.rival_depth)
                nc = apply(self.w, ch, act)
                nc = nc if nc is not None else ch
            else:
                moves = [nx for nx, _c, _a in self.w.neighbors(ch, allow_tunnels=False)
                         if nx != self.w.depot]
                nc = moves[int(self.rng.integers(len(moves)))] if moves else ch
            new.append(nc)
            base = float(self.w.cost_map[nc]) if nc != ch else 3.0
            self.chaser_busy[i] = T + base * (1 + 0.45 * self.rw.congestion(slot, self.zone[nc]))
        self.chasers = new

    def check_interceptions(self, T):
        s = self.P.settings
        for i, ch in enumerate(self.chasers):
            for v in self.vans:
                if v.cell == ch and v.cell != self.w.depot:
                    self.res.interceptions += 1
                    v.busy_until = max(v.busy_until, T) + s.intercept_penalty
                    self._log(T, f"V{v.id} INTERCEPTED by chaser {i} at {ch}")
                    self.chasers[i] = self._spawn_chaser(away_from=v.cell)
                    self.chaser_busy[i] = T + 20.0
                    v.dirty = True if (v.route or v.load) else False
                    break

    # ------------------------------------------------------------------ main loop
    def run(self, frame_every=10.0) -> DayResult:
        t_start = time.perf_counter()
        H, L = self.H, self.L
        events = {}
        for e in self.events:
            if 0 <= e["slot"] < H:
                events.setdefault(e["slot"], []).append(e)
        if self.config == "C0":
            self.c0_plan()
        else:
            self.schedule(0, 0.0)
        end = H * L * 1.5                      # vans may finish late (overtime)
        T = 0.0
        dt = 1.0
        next_chaser = self.chaser_period
        last_slot = -1
        next_frame = 0.0
        while T < end:
            slot = self.slot_of(T)
            if int(T // L) != last_slot and T < H * L:
                last_slot = int(T // L)
                if slot >= 0 and T >= (self.swarm_until if self.swarm_until > 0 else 1e18):
                    self.chasers = self.chasers[:self.n_chasers]
                    self.chaser_busy = self.chaser_busy[:self.n_chasers]
                    self.swarm_until = -1
                for e in events.get(slot, []):
                    self.apply_event(e, T)
                # dynamic repair: a van booked for this slot is still out -> schedule again
                if self.config != "C0" and self.dynamic and slot > 0 and not events.get(slot):
                    late = [vid for (vid, t), pids in self.plan.items() if t == slot and
                            any(p in self.pending for p in pids) and
                            (self.vans[vid].route or self.vans[vid].load)]
                    if late:
                        self._log(T, f"vans {late} still out at slot start -> reschedule")
                        self.schedule(slot, T, reason="late_van")
            # departures (the schedule, or greedy for C0)
            if T < H * L:
                if self.config == "C0":            # back-to-back OEL trips, no slots
                    for vid, pids in self.c0_trips(slot, T).items():
                        self.start_trip(self.vans[vid], pids, slot, T)
                else:
                    for (vid, t), pids in sorted(self.plan.items(), key=lambda x: x[0][1]):
                        if t > slot:
                            continue
                        v = self.vans[vid]
                        live = [p for p in pids if p in self.pending]
                        if not live:
                            continue
                        if self._can_depart(v, slot, T):
                            if self.start_trip(v, live, slot, T):
                                self.plan[(vid, t)] = []
                # idle vans with low battery charge when a bay is free
                for v in self.vans:
                    if (not v.route and not v.load and v.cell == self.w.depot and not v.broken
                            and T >= v.charging_until
                            and v.battery < 0.45 * self.P.settings.battery_capacity):
                        self.start_charge(v, slot, T)
            # van moves
            for v in self.vans:
                if v.route and T >= v.busy_until:
                    self.van_move(v, T)
            self.chaser_moves(T)
            self.check_interceptions(T)
            if self.record and T >= next_frame:
                self.res.frames.append({"t": T, "vans": [v.cell for v in self.vans],
                                        "chasers": list(self.chasers),
                                        "loads": [list(v.load) for v in self.vans],
                                        "routes": [v.cells for v in self.vans],
                                        "charging": [T < v.charging_until for v in self.vans],
                                        "broken": [v.broken for v in self.vans],
                                        "battery": [v.battery for v in self.vans]})
                next_frame += frame_every
            T += dt
            if T >= H * L and not any(v.route for v in self.vans) and \
                    (not self.pending or T >= H * L):
                break
        # tally
        r = self.res
        for pid in self.parcels:
            if pid in self.delivered:
                st = self.delivered[pid][1]
                if st == "on_time":
                    r.on_time += 1
                elif st == "late":
                    r.late += 1
                else:
                    r.early += 1
            else:
                r.undelivered += 1
        r.sim_time_s = time.perf_counter() - t_start
        return r
