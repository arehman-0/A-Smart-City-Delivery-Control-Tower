"""Task 2 - Fleet scheduling as a Constraint Satisfaction Problem (written from scratch).

VARIABLES   X_p = (vehicle v, slot t)  for every parcel p still to deliver.
DOMAINS     all (v, t) that pass the UNARY rules (a), (b), (d1) and the disruptions.
A vehicle "trip" T(v,t) = { p : X_p = (v,t) }: the van leaves the depot at the start of slot t
with these parcels, delivers them and comes back (one trip per vehicle per slot).

CONSTRAINTS
 (a) time window      earliest_p <= t <= latest_p                         unary
 (b) special parcels  class_p in capabilities(v)                          unary
 (c) capacity         |T(v,t)| <= C                                       n-ary (count)
 (d) travel time      every pair in T(v,t): d->p->q->d fits in a slot   binary (pair table)
                      the whole trip: TSP(depot, T(v,t), depot) <= L    n-ary (exact Held-Karp)
                      (all travel times come from cost(a, b) of the OEL planner)
 (e) depot / charging a battery lasts K = floor(E / slot) slots of driving.  A van that has
                      driven K slots in a row must spend its next (non-outage) slot charging
                      in a depot bay before it drives again; at most B vans charge in the
                      same slot.  (Shorter runs are topped up on an ordinary plug when idle.)
 (f) TWIST rule       tunnel exclusivity: a teleport tunnel carries at most one van per slot.
                      need(p) = tunnels on p's cheapest depot round trip; two parcels in the
                      same slot on DIFFERENT vans must have disjoint need() sets   binary
Disruptions add unary rules: depot outage removes slots, a breakdown removes (v, t >= s).

SOLVERS
  backtracking(...)  chronological backtracking with optional MRV, forward checking, LCV
  min_conflicts(...) local search over complete assignments (random restarts)
"""
from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class CSPResult:
    method: str
    solved: bool
    assignment: dict = field(default_factory=dict)       # pid -> (v, t)
    assignments_tried: int = 0
    backtracks: int = 0
    pruned: int = 0
    runtime_s: float = 0.0
    status: str = "ok"
    conflicts: int = 0
    steps: int = 0
    history: list = field(default_factory=list)          # min-conflicts: conflicts per step


class FleetCSP:
    def __init__(self, project, city, parcels, risk=None, start_slot=0, blocked_slots=(),
                 broken=None, battery_slots=None, unavailable=None, relax_windows=False):
        self.P = project
        self.city = city
        self.parcels = list(parcels)
        self.ids = [p.pid for p in self.parcels]
        self.by_id = {p.pid: p for p in self.parcels}
        self.F = project.fleet_size
        self.C = project.capacity
        self.H = project.horizon
        self.B = project.bays
        # rule (d) uses a traffic margin: a trip must fit in `trip_slack` of the slot
        self.L = project.settings.slot_length * project.settings.trip_slack
        self.K = max(1, int(project.settings.battery_capacity // project.settings.slot_length))
        self.start_slot = start_slot
        self.blocked = set(blocked_slots)                  # depot outage slots
        self.broken = dict(broken or {})                   # v -> first unavailable slot
        self.unavail = {v: set(s) for v, s in (unavailable or {}).items()}  # van still out
        self.battery0 = dict(battery_slots or {})          # v -> current run of driven slots
        self.relax = relax_windows
        self.risk = risk
        self._precompute()
        self.dom0 = {pid: self._unary_domain(self.by_id[pid]) for pid in self.ids}

    # ------------------------------------------------------------------ precomputation
    def _precompute(self):
        c, depot = self.city, self.city.depot
        cells = [depot] + [p.cell for p in self.parcels]
        self.cells = cells
        idx = {pid: k + 1 for k, pid in enumerate(self.ids)}
        self.ix = idx
        m = len(cells)
        # cost matrix M[a][b] = cost(cells[a], cells[b])  (OEL planner cost function)
        cols = [c.dist_to(cells[b], self.risk) for b in range(m)]
        self.M = [[0.0 if a == b else float(cols[b][c.world.idx(cells[a])]) for b in range(m)]
                  for a in range(m)]
        self.rt = {pid: self.M[0][idx[pid]] + self.M[idx[pid]][0] for pid in self.ids}
        # pairwise travel-time table for rule (d)
        self.pair_ok = {}
        for p, q in itertools.combinations(self.ids, 2):
            i, j = idx[p], idx[q]
            best = min(self.M[0][i] + self.M[i][j] + self.M[j][0],
                       self.M[0][j] + self.M[j][i] + self.M[i][0])
            ok = best <= self.L
            self.pair_ok[(p, q)] = self.pair_ok[(q, p)] = ok
        # tunnel needs for rule (f)
        self.need = {pid: frozenset() for pid in self.ids}
        for k in range(len(c.tunnels)):
            d_back = c.dist_to(depot, self.risk, banned=(k,))
            d_out = c.dist_from(depot, self.risk, banned=(k,))
            for pid in self.ids:
                cell = self.by_id[pid].cell
                rt_k = d_out[c.world.idx(cell)] + d_back[c.world.idx(cell)]
                if rt_k > self.rt[pid] + 1e-9:
                    self.need[pid] = self.need[pid] | {k}
        self._tour_cache = {}

    def _unary_domain(self, p):
        out = []
        lo = max(p.earliest, self.start_slot)
        hi = p.latest if not self.relax else self.H - 1
        if self.relax and lo > hi:
            lo = self.start_slot
        for t in range(lo, hi + 1):
            if t in self.blocked:
                continue
            for v in range(self.F):
                if p.cls not in self.P.capabilities[v]:
                    continue                                     # (b)
                if v in self.broken and t >= self.broken[v]:
                    continue                                     # breakdown
                if t in self.unavail.get(v, set()):
                    continue                                     # van not at the depot
                if self.rt[p.pid] > self.L:
                    continue                                     # (d) unary part
                out.append((v, t))
        return out

    # ------------------------------------------------------------------ rule (d): trip time
    def tour_cost(self, pids) -> float:
        """Exact cheapest depot -> all parcels -> depot tour (Held-Karp DP, asymmetric)."""
        key = frozenset(pids)
        v = self._tour_cache.get(key)
        if v is not None:
            return v
        nodes = [self.ix[p] for p in pids]
        n = len(nodes)
        if n == 0:
            res = 0.0
        elif n == 1:
            res = self.M[0][nodes[0]] + self.M[nodes[0]][0]
        elif n <= 9:
            M = self.M
            dp = {}
            for j in range(n):
                dp[(1 << j, j)] = M[0][nodes[j]]
            for mask in range(1, 1 << n):
                for j in range(n):
                    cur = dp.get((mask, j))
                    if cur is None:
                        continue
                    for k in range(n):
                        if mask >> k & 1:
                            continue
                        nm = mask | (1 << k)
                        val = cur + M[nodes[j]][nodes[k]]
                        if val < dp.get((nm, k), INF):
                            dp[(nm, k)] = val
            full = (1 << n) - 1
            res = min(dp[(full, j)] + M[nodes[j]][0] for j in range(n))
        else:                      # only reached by min-conflicts on overloaded trips
            res = self._insertion_tour(nodes)
        self._tour_cache[key] = res
        return res

    def _insertion_tour(self, nodes):
        M = self.M
        tour = [0, 0]
        for x in nodes:
            best, pos = INF, 1
            for i in range(len(tour) - 1):
                d = M[tour[i]][x] + M[x][tour[i + 1]] - M[tour[i]][tour[i + 1]]
                if d < best:
                    best, pos = d, i + 1
            tour.insert(pos, x)
        return sum(M[a][b] for a, b in zip(tour[:-1], tour[1:]))

    # ------------------------------------------------------------------ rule (e): charging
    def charge_events(self, active_slots, v=None):
        """Scan the rest of the day for one van -> (violations, bay-charging slots).
        After K driven slots in a row the van MUST charge in a bay in its next non-outage
        slot; driving instead is a violation.  Such a charge can never disappear when the
        partial assignment is extended, so pruning on the bay count is sound."""
        used = self.battery0.get(v, 0) if v is not None else 0
        viol, charges = 0, []
        for s in range(self.start_slot, self.H):
            if s in self.blocked:                 # depot outage: no driving, no power
                continue
            if s in active_slots:
                if used >= self.K:
                    viol += 1                     # would drive on an empty battery
                used += 1
            else:
                if used >= self.K:
                    charges.append(s)             # fast charge in a depot bay
                used = 0                          # idle slot: (top-up) charge
        return viol, charges

    # ------------------------------------------------------------------ full check
    def violations(self, assignment) -> list:
        """Every violated constraint of a (complete) assignment - used by tests and min-conflicts."""
        out = []
        trips = {}
        for pid, (v, t) in assignment.items():
            trips.setdefault((v, t), []).append(pid)
            p = self.by_id[pid]
            if not self.relax and not (p.earliest <= t <= p.latest):
                out.append(("a", pid))
            if p.cls not in self.P.capabilities[v]:
                out.append(("b", pid))
        for (v, t), ps in trips.items():
            if len(ps) > self.C:
                out.append(("c", (v, t)))
            if self.tour_cost(ps) > self.L + 1e-9:
                out.append(("d", (v, t)))
        out += self._e_violations(trips)
        out += self._f_violations(trips)
        return out

    def _e_violations(self, trips):
        out = []
        per_slot = {}
        for v in range(self.F):
            act = {t for (vv, t) in trips if vv == v}
            viol, charges = self.charge_events(act, v)
            if viol:
                out.append(("e-run", v))
            for s in charges:
                per_slot[s] = per_slot.get(s, 0) + 1
        for s, k in per_slot.items():
            if k > self.B:
                out.append(("e-bay", s))
        return out

    def _f_violations(self, trips):
        out = []
        for t in range(self.H):
            owners = {}
            for (v, tt), ps in trips.items():
                if tt != t:
                    continue
                for pid in ps:
                    for k in self.need[pid]:
                        owners.setdefault(k, set()).add(v)
            for k, vs in owners.items():
                if len(vs) > 1:
                    out.append(("f", (t, k)))
        return out

    # ================================================================== BACKTRACKING
    def backtracking(self, mrv=True, fc=True, lcv=True, max_assignments=200_000,
                     time_limit=60.0, seed=0, early=True, events=None) -> CSPResult:
        name = "Backtracking" + ("+MRV" if mrv else "") + ("+FC" if fc else "") + ("+LCV" if lcv else "")
        res = CSPResult(name, False)
        t0 = time.perf_counter()
        rng = random.Random(seed)
        dom = {pid: list(d) for pid, d in self.dom0.items()}
        if any(len(d) == 0 for d in dom.values()):
            res.status = "empty_domain"
            res.runtime_s = time.perf_counter() - t0
            return res
        order0 = list(self.ids)
        rng.shuffle(order0)
        st = _State(self)
        st.possible = {}
        for d in dom.values():
            for w in d:
                st.possible[w] = st.possible.get(w, 0) + 1
        assignment = {}
        unassigned = set(self.ids)

        def take(pid):                       # pid leaves the unassigned set
            unassigned.discard(pid)
            for w in dom[pid]:
                st.possible[w] -= 1

        def give_back(pid):
            unassigned.add(pid)
            for w in dom[pid]:
                st.possible[w] = st.possible.get(w, 0) + 1

        def select():
            if not mrv:
                for pid in order0:
                    if pid in unassigned:
                        return pid
            # MRV, tie-break: degree (special class, tunnel needs), then id
            return min(unassigned, key=lambda p: (len(dom[p]), -len(self.need[p]),
                                                  self.by_id[p].cls == "standard", p))

        def order_values(pid):
            vals = list(dom[pid])
            if not lcv:
                return sorted(vals, key=lambda w: w[1]) if early else vals
            scored = []
            for val in vals:
                if not st.consistent(pid, val):
                    scored.append((INF, val))
                    continue
                st.add(pid, val)
                lost = 0
                for q in unassigned:
                    if q == pid:
                        continue
                    for w in dom[q]:
                        if w[1] == val[1] and not st.consistent(q, w):
                            lost += 1
                st.remove(pid, val)
                # LCV: rule out the fewest options of the other parcels; ties -> earliest slot
                # (keeps slack for delays), then join an already open trip
                if early:
                    scored.append((val[1], lost, -len(st.trips.get(val, ())), val))
                else:
                    scored.append((lost, val[1], -len(st.trips.get(val, ())), val))
            scored.sort(key=lambda x: x[:-1])
            return [s[-1] for s in scored]

        def forward_check(pid, val):
            """Remove values of other variables that conflict with the new assignment."""
            removed = []
            for q in unassigned:
                keep = []
                for w in dom[q]:
                    if st.consistent(q, w):
                        keep.append(w)
                    else:
                        removed.append((q, w))
                        st.possible[w] -= 1
                if len(keep) != len(dom[q]):
                    dom[q] = keep
                    if not keep:
                        return removed, False
            return removed, True

        def undo(removed):
            for q, w in removed:
                dom[q].append(w)
                st.possible[w] = st.possible.get(w, 0) + 1

        def bt():
            if not unassigned:
                return True
            if res.assignments_tried >= max_assignments or time.perf_counter() - t0 > time_limit:
                res.status = "limit"
                return False
            pid = select()
            if events is not None:              # search trace (used only by the animation)
                events.append(("select", pid, len(dom[pid]), len(unassigned)))
            take(pid)
            for val in order_values(pid):
                if not st.consistent(pid, val):
                    continue
                res.assignments_tried += 1
                st.add(pid, val)
                assignment[pid] = val
                if events is not None:
                    events.append(("assign", pid, val))
                if fc:
                    removed, ok = forward_check(pid, val)
                    res.pruned += len(removed)
                    if events is not None:
                        events.append(("prune", pid, len(removed), ok))
                    if ok and st.bays_ok_global() and bt():
                        return True
                    undo(removed)
                else:
                    if st.bays_ok_global() and bt():
                        return True
                st.remove(pid, val)
                del assignment[pid]
                if events is not None:
                    events.append(("unassign", pid, val))
                if res.status == "limit":
                    break
            give_back(pid)
            res.backtracks += 1
            if events is not None:
                events.append(("backtrack", pid))
            return False

        import sys
        sys.setrecursionlimit(max(10_000, 4 * len(self.ids) + 100))
        ok = bt()
        res.runtime_s = time.perf_counter() - t0
        if ok and not self.violations(assignment):
            res.solved = True
            res.assignment = dict(assignment)
        elif res.status == "ok":
            res.status = "unsatisfiable"
        return res

    # ================================================================== MIN-CONFLICTS
    def min_conflicts(self, max_steps=20_000, seed=0, restarts=5, time_limit=120.0,
                      p_random=0.05) -> CSPResult:
        res = CSPResult("Min-conflicts", False)
        t0 = time.perf_counter()
        rng = random.Random(seed)
        if any(len(d) == 0 for d in self.dom0.values()):
            res.status = "empty_domain"
            return res
        best_assign, best_conf = None, INF
        for _restart in range(restarts):
            st = _State(self)
            assign = {}
            # greedy initial assignment: each variable takes its least-conflicting value
            order = sorted(self.ids, key=lambda p: len(self.dom0[p]))
            for pid in order:
                val = min(self.dom0[pid], key=lambda w: (st.local_conflicts(pid, w), rng.random()))
                st.add(pid, val)
                assign[pid] = val
                res.assignments_tried += 1
            conf = st.total_conflicts()
            res.history.append(conf)
            for step in range(max_steps):
                if conf == 0 or time.perf_counter() - t0 > time_limit:
                    break
                conflicted = st.conflicted_vars()
                if not conflicted:
                    conf = 0
                    break
                pid = rng.choice(conflicted)
                old = assign[pid]
                st.remove(pid, old)
                if rng.random() < p_random:              # random walk step (escape plateaus)
                    val = rng.choice(self.dom0[pid])
                else:
                    scores = [(st.local_conflicts(pid, w), rng.random(), w) for w in self.dom0[pid]]
                    val = min(scores)[2]
                st.add(pid, val)
                assign[pid] = val
                res.assignments_tried += 1
                res.steps += 1
                conf = st.total_conflicts()
                res.history.append(conf)
            if conf < best_conf:
                best_conf, best_assign = conf, dict(assign)
            if conf == 0 or time.perf_counter() - t0 > time_limit:
                break
        res.runtime_s = time.perf_counter() - t0
        res.conflicts = int(best_conf)
        res.assignment = best_assign or {}
        res.solved = best_conf == 0 and not self.violations(res.assignment)
        if not res.solved:
            res.status = "not_converged"
        return res


class _State:
    """Incremental bookkeeping of a (partial) assignment for fast constraint checks."""

    def __init__(self, csp: FleetCSP):
        self.c = csp
        self.trips = {}                    # (v,t) -> list of pids
        self.active = {v: set() for v in range(csp.F)}
        self.act_count = {}                # (v,t) -> #parcels (for active bookkeeping)
        self.owner = {}                    # (t, k) -> {v: refcount}
        self.where = {}
        self.possible = None               # (v,t) -> #unassigned vars that may still take it

    def add(self, pid, val):
        v, t = val
        self.trips.setdefault(val, []).append(pid)
        self.act_count[val] = self.act_count.get(val, 0) + 1
        self.active[v].add(t)
        for k in self.c.need[pid]:
            d = self.owner.setdefault((t, k), {})
            d[v] = d.get(v, 0) + 1
        self.where[pid] = val

    def remove(self, pid, val):
        v, t = val
        self.trips[val].remove(pid)
        if not self.trips[val]:
            del self.trips[val]
        self.act_count[val] -= 1
        if self.act_count[val] == 0:
            del self.act_count[val]
            self.active[v].discard(t)
        for k in self.c.need[pid]:
            d = self.owner[(t, k)]
            d[v] -= 1
            if d[v] == 0:
                del d[v]
        del self.where[pid]

    # ---- backtracking consistency of adding pid := val to the current partial assignment
    def consistent(self, pid, val) -> bool:
        c = self.c
        v, t = val
        trip = self.trips.get(val, [])
        if len(trip) + 1 > c.C:                                        # (c)
            return False
        for q in trip:                                                 # (d) pairwise
            if not c.pair_ok[(pid, q)]:
                return False
        if trip and c.tour_cost(trip + [pid]) > c.L + 1e-9:          # (d) whole trip
            return False
        for k in c.need[pid]:                                          # (f)
            d = self.owner.get((t, k))
            if d and any(o != v for o in d):
                return False
        if t not in self.active[v]:                                    # (e)
            act = self.active[v] | {t}
            viol, charges = c.charge_events(act, v)
            if viol:
                return False
            if not self._bays_ok(v, charges):
                return False
        return True

    def _bays_ok(self, v_new, charges_new):
        """(e) bays: every listed charge is mandatory (see charge_events), so more than B of
        them in one slot can never be repaired by extending the assignment."""
        c = self.c
        count = {}
        for u in range(c.F):
            ch = charges_new if u == v_new else c.charge_events(self.active[u], u)[1]
            for s in ch:
                count[s] = count.get(s, 0) + 1
                if count[s] > c.B:
                    return False
        return True

    def bays_ok_global(self) -> bool:
        return self._bays_ok(None, None)

    # ---- min-conflicts helpers (complete assignments)
    def local_conflicts(self, pid, val) -> int:
        c = self.c
        v, t = val
        trip = self.trips.get(val, [])
        n = 0
        if len(trip) + 1 > c.C:
            n += len(trip) + 1 - c.C
        if c.tour_cost(trip + [pid]) > c.L + 1e-9:
            n += 1
        for k in c.need[pid]:
            d = self.owner.get((t, k))
            if d:
                n += sum(cnt for o, cnt in d.items() if o != v)
        act = self.active[v] | {t}
        viol, charges = c.charge_events(act, v)
        n += viol
        count = {}
        for vv in range(c.F):
            ch = charges if vv == v else c.charge_events(self.active[vv], vv)[1]
            for s in ch:
                count[s] = count.get(s, 0) + 1
        n += sum(k - c.B for k in count.values() if k > c.B)
        return n

    def total_conflicts(self) -> int:
        c = self.c
        n = 0
        for val, trip in self.trips.items():
            if len(trip) > c.C:
                n += len(trip) - c.C
            if c.tour_cost(trip) > c.L + 1e-9:
                n += 1
        for (t, k), d in self.owner.items():
            if len(d) > 1:
                n += len(d) - 1
        count = {}
        for v in range(c.F):
            viol, ch = c.charge_events(self.active[v], v)
            n += viol
            for s in ch:
                count[s] = count.get(s, 0) + 1
        n += sum(k - c.B for k in count.values() if k > c.B)
        return n

    def conflicted_vars(self) -> list:
        c = self.c
        bad = set()
        for val, trip in self.trips.items():
            if len(trip) > c.C or c.tour_cost(trip) > c.L + 1e-9:
                bad.update(trip)
        for (t, k), d in self.owner.items():
            if len(d) > 1:
                for val, trip in self.trips.items():
                    if val[1] == t:
                        bad.update(p for p in trip if k in c.need[p])
        count, by_slot = {}, {}
        for v in range(c.F):
            viol, ch = c.charge_events(self.active[v], v)
            if viol:
                bad.update(p for val, trip in self.trips.items() if val[0] == v for p in trip)
            for s in ch:
                count[s] = count.get(s, 0) + 1
                by_slot.setdefault(s, []).append(v)
        for s, k in count.items():
            if k > c.B:
                for v in by_slot[s]:      # vans charging in an over-full slot: move their trips
                    bad.update(p for val, trip in self.trips.items()
                               if val[0] == v and val[1] in (s - 1, s + 1) for p in trip)
        return sorted(bad)


def schedule_table(csp: FleetCSP, assignment: dict):
    """Rows (vehicle, slot, parcels, tour cost, tunnels) for reports / the dashboard."""
    trips = {}
    for pid, val in assignment.items():
        trips.setdefault(val, []).append(pid)
    rows = []
    for (v, t), ps in sorted(trips.items(), key=lambda x: (x[0][1], x[0][0])):
        tun = sorted({k for p in ps for k in csp.need[p]})
        rows.append({"slot": t, "vehicle": f"V{v}", "parcels": " ".join(str(p) for p in sorted(ps)),
                     "n": len(ps), "trip_cost": round(csp.tour_cost(ps), 1),
                     "classes": ",".join(sorted({csp.by_id[p].cls for p in ps})),
                     "tunnels": ",".join(f"T{k + 1}" for k in tun) or "-"})
    return rows
