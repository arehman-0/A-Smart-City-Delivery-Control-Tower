"""Task 3 - Delivery risk: ground-truth simulator, Bayesian network, inference, risk-aware costs.

1. GROUND TRUTH (`RiskWorld`) - a mechanistic simulator of the city's traffic, NOT a set of
   probability tables.  Per day: weather.  Per (slot, corridor): a latent traffic density
   (corridor base + rush hour + weather + noise) -> congestion; sensor outages (storms knock
   out traffic sensors).  Per (van, slot): driver fatigue (grows with rush hour AND with the
   hours already driven - the latter is NOT in our network).  Per leg: a travel-time ratio
   (1 + congestion + outage + fatigue + storm effects + noise); "delay" = ratio > 1.35.
   The ratio is also the cost multiplier the vans really experience in the day simulation.

2. BAYESIAN NETWORK (7 nodes, ours):
        Weather --> Congestion <-- RushHour        Corridor --> Congestion
        Weather --> SensorOutage                   RushHour --> DriverFatigue
        Congestion, SensorOutage, DriverFatigue --> Delay
   Every CPT is estimated by COUNTING over >= 2,000 simulated days (Laplace smoothing).
   Exact inference: pgmpy VariableElimination.  Approximate: our own rejection sampling.

3. RISK-AWARE COSTS: m(cell, slot) = 1 + lambda * P(Delay = yes | weather, rush(slot),
   corridor(cell) [, observed outage / fatigue]);  cost'(road) = cost(road) * m.
"""
from __future__ import annotations

import time
from itertools import product

import numpy as np

WEATHER = ["clear", "rain", "storm"]
CORRIDORS = ["north", "south", "east", "west", "centre"]
YN = ["no", "yes"]
LEVEL = ["low", "high"]

NODES = ["Weather", "RushHour", "Corridor", "Congestion", "SensorOutage", "DriverFatigue", "Delay"]
STATES = {"Weather": WEATHER, "RushHour": YN, "Corridor": CORRIDORS, "Congestion": LEVEL,
          "SensorOutage": YN, "DriverFatigue": YN, "Delay": YN}
PARENTS = {"Weather": [], "RushHour": [], "Corridor": [],
           "Congestion": ["Weather", "RushHour", "Corridor"],
           "SensorOutage": ["Weather"],
           "DriverFatigue": ["RushHour"],
           "Delay": ["Congestion", "SensorOutage", "DriverFatigue"]}
TOPO = ["Weather", "RushHour", "Corridor", "Congestion", "SensorOutage", "DriverFatigue", "Delay"]


# =============================================================================== geography
def corridor_of(cell, n):
    r, c = cell
    mid = (n - 1) / 2
    dr, dc = r - mid, c - mid
    if abs(dr) <= n / 5 and abs(dc) <= n / 5:
        return "centre"
    if abs(dr) >= abs(dc):
        return "north" if dr < 0 else "south"
    return "east" if dc > 0 else "west"


def corridor_grid(n):
    out = np.empty((n, n), dtype=object)
    for r in range(n):
        for c in range(n):
            out[r, c] = corridor_of((r, c), n)
    return out


def rush_slots(H):
    """Morning and evening rush: 20-35 % and 70-85 % of the working day."""
    lo1, hi1 = int(0.2 * H), int(0.35 * H)
    lo2, hi2 = int(0.7 * H), int(0.85 * H)
    return set(range(lo1, hi1 + 1)) | set(range(lo2, hi2 + 1))


# =============================================================================== ground truth
class RiskWorld:
    """The 'real' traffic process (our simulator).  All randomness is seeded."""
    P_WEATHER = [0.55, 0.30, 0.15]
    BASE = {"north": 0.30, "south": 0.35, "east": 0.50, "west": 0.25, "centre": 0.55}
    W_EFFECT = {"clear": 0.0, "rain": 0.10, "storm": 0.22}
    P_OUTAGE = {"clear": 0.04, "rain": 0.10, "storm": 0.30}

    def __init__(self, H, n_vans, seed=0, weather=None):
        self.H = H
        self.rng = np.random.default_rng(seed)
        self.rush = rush_slots(H)
        self.weather = weather or WEATHER[self.rng.choice(3, p=self.P_WEATHER)]
        self.n_vans = n_vans
        self._cong = {}
        self._out = {}
        self._fat = {}
        self.driven = [0] * n_vans          # slots driven (fatigue memory, hidden from the BN)

    def congestion(self, t, z):
        key = (t, z)
        if key not in self._cong:
            dens = self.BASE[z] + 0.22 * (t in self.rush) + self.W_EFFECT[self.weather] \
                + self.rng.normal(0, 0.12)
            self._cong[key] = int(dens > 0.62)
        return self._cong[key]

    def outage(self, t, z):
        key = (t, z)
        if key not in self._out:
            self._out[key] = int(self.rng.random() < self.P_OUTAGE[self.weather])
        return self._out[key]

    def fatigue(self, v, t):
        key = (v, t)
        if key not in self._fat:
            p = 0.05 + 0.15 * (t in self.rush) + 0.03 * self.driven[v % self.n_vans]
            self._fat[key] = int(self.rng.random() < min(0.9, p))
        return self._fat[key]

    def ratio(self, v, t, z, noise=True):
        """Travel-time multiplier of van v in corridor z during slot t."""
        c, s, f = self.congestion(t, z), self.outage(t, z), self.fatigue(v, t)
        r = 1 + 0.45 * c + 0.30 * s + 0.25 * f + 0.15 * (self.weather == "storm")
        if noise:
            r += abs(self.rng.normal(0, 0.10))
        return r

    def leg_record(self, v, t, z):
        r = self.ratio(v, t, z)
        return {"Weather": self.weather, "RushHour": YN[int(t in self.rush)], "Corridor": z,
                "Congestion": LEVEL[self.congestion(t, z)], "SensorOutage": YN[self.outage(t, z)],
                "DriverFatigue": YN[self.fatigue(v, t)], "Delay": YN[int(r > 1.35)], "ratio": r}


def simulate_records(n_days, H, n_vans, legs_per_day, n_grid, seed=0, cells=None):
    """Run the simulator for `n_days` days; one record per delivery leg."""
    rng = np.random.default_rng(seed)
    recs = []
    for d in range(n_days):
        rw = RiskWorld(H, n_vans, seed=int(rng.integers(2**31)))
        for _ in range(legs_per_day):
            t = int(rng.integers(H))
            v = int(rng.integers(n_vans))
            if cells:
                z = corridor_of(cells[int(rng.integers(len(cells)))], n_grid)
            else:
                z = CORRIDORS[int(rng.integers(5))]
            recs.append(rw.leg_record(v, t, z))
            rw.driven[v] += 1
    return recs


# =============================================================================== Bayesian net
class DelayBN:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.cpt = {}           # node -> array shape (|parents states|..., |node states|)
        self.counts = {}
        self.n_records = 0

    # ---- learning by counting
    def fit(self, records):
        self.n_records = len(records)
        idx = {v: {s: i for i, s in enumerate(STATES[v])} for v in NODES}
        for node in NODES:
            shape = [len(STATES[p]) for p in PARENTS[node]] + [len(STATES[node])]
            cnt = np.zeros(shape)
            for rec in records:
                key = tuple(idx[p][rec[p]] for p in PARENTS[node]) + (idx[node][rec[node]],)
                cnt[key] += 1
            self.counts[node] = cnt
            sm = cnt + self.alpha
            self.cpt[node] = sm / sm.sum(axis=-1, keepdims=True)
        return self

    def cpt_rows(self, node):
        """Readable CPT rows for the report (parent assignment -> P(node = state))."""
        rows = []
        pars = PARENTS[node]
        for combo in product(*[range(len(STATES[p])) for p in pars]):
            row = {p: STATES[p][i] for p, i in zip(pars, combo)}
            n = float(self.counts[node][combo].sum())
            for j, s in enumerate(STATES[node]):
                row[f"P({s})"] = float(self.cpt[node][combo + (j,)])
            row["count"] = int(n)
            rows.append(row)
        return rows

    # ---- pgmpy model for exact inference
    def to_pgmpy(self):
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.models import DiscreteBayesianNetwork
        edges = [(p, c) for c in NODES for p in PARENTS[c]]
        m = DiscreteBayesianNetwork(edges)
        for node in NODES:
            pars = PARENTS[node]
            arr = self.cpt[node]
            k = len(STATES[node])
            # pgmpy wants rows = node states, columns = parent combos (first parent slowest)
            values = arr.reshape(-1, k).T
            cpd = TabularCPD(node, k, values.tolist(),
                             evidence=pars or None,
                             evidence_card=[len(STATES[p]) for p in pars] or None,
                             state_names={v: STATES[v] for v in [node] + pars})
            m.add_cpds(cpd)
        assert m.check_model()
        self._pg = m
        from pgmpy.inference import VariableElimination
        self._ve = VariableElimination(m)
        return m

    def exact(self, var, evidence):
        if not hasattr(self, "_ve"):
            self.to_pgmpy()
        q = self._ve.query([var], evidence=evidence, show_progress=False)
        return dict(zip(q.state_names[var], [float(x) for x in q.values]))

    # ---- our rejection sampling
    def prior_sample(self, rng):
        s = {}
        for node in TOPO:
            key = tuple(STATES[p].index(s[p]) for p in PARENTS[node])
            probs = self.cpt[node][key]
            s[node] = STATES[node][int(rng.choice(len(probs), p=probs))]
        return s

    def prior_samples_vectorised(self, N, rng):
        """N prior samples at once (same algorithm, NumPy per node in topological order)."""
        out = {}
        for node in TOPO:
            pars = PARENTS[node]
            table = self.cpt[node]
            if pars:
                probs = table[tuple(out[p] for p in pars)]          # (N, k)
            else:
                probs = np.broadcast_to(table, (N, table.shape[-1]))
            u = rng.random(N)[:, None]
            out[node] = (u > np.cumsum(probs, axis=1)).sum(axis=1)
            out[node] = np.minimum(out[node], table.shape[-1] - 1)
        return out

    def rejection_sampling(self, var, evidence, N, rng, vectorised=True):
        """P(var | evidence) by rejection sampling: draw N prior samples, keep those that
        agree with the evidence, count the query variable.  Returns (dist, accepted)."""
        if vectorised:
            smp = self.prior_samples_vectorised(N, rng)
            keep = np.ones(N, dtype=bool)
            for e, val in evidence.items():
                keep &= smp[e] == STATES[e].index(val)
            acc = int(keep.sum())
            if acc == 0:
                return {s: float("nan") for s in STATES[var]}, 0
            vals = smp[var][keep]
            return {s: float((vals == i).mean()) for i, s in enumerate(STATES[var])}, acc
        counts = {s: 0 for s in STATES[var]}
        acc = 0
        for _ in range(N):
            s = self.prior_sample(rng)
            if all(s[e] == v for e, v in evidence.items()):
                acc += 1
                counts[s[var]] += 1
        if acc == 0:
            return {s: float("nan") for s in STATES[var]}, 0
        return {s: c / acc for s, c in counts.items()}, acc

    # ---- risk for planning
    def p_delay(self, weather=None, rush=None, corridor=None, outage=None, fatigue=None):
        ev = {}
        if weather is not None:
            ev["Weather"] = weather
        if rush is not None:
            ev["RushHour"] = YN[int(bool(rush))]
        if corridor is not None:
            ev["Corridor"] = corridor
        if outage is not None:
            ev["SensorOutage"] = YN[int(bool(outage))]
        if fatigue is not None:
            ev["DriverFatigue"] = YN[int(bool(fatigue))]
        return self.exact("Delay", ev)["yes"]


class RiskMap:
    """Per-cell multipliers 1 + lambda * P(delay) for a (weather, slot) situation."""

    def __init__(self, bn: DelayBN, n, H, lam):
        self.bn = bn
        self.n = n
        self.H = H
        self.lam = lam
        self.rush = rush_slots(H)
        self.zone = corridor_grid(n)
        self._cache = {}

    def p_by_corridor(self, weather, slot, outage=None):
        key = ("p", weather, slot in self.rush, outage)
        if key not in self._cache:
            self._cache[key] = {z: self.bn.p_delay(weather, slot in self.rush, z, outage)
                                for z in CORRIDORS}
        return self._cache[key]

    def p_map(self, weather, slot, outage=None):
        pz = self.p_by_corridor(weather, slot, outage)
        return np.vectorize(lambda z: pz[z])(self.zone).astype(float)

    def multiplier(self, weather, slot, outage=None):
        key = ("m", weather, slot in self.rush, outage)
        if key not in self._cache:
            self._cache[key] = 1.0 + self.lam * self.p_map(weather, slot, outage)
        return self._cache[key]


def time_it(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0
