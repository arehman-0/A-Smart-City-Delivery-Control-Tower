"""Task 2 experiments - fleet scheduling CSP.

T2a  the constraint table (formal model)
T2b  assignments tried + run time of every method on the daily (35) and stress (107) instances
     (daily: 10 days, stress: 10 seeds -> mean +/- 95 % CI); every solution is re-verified
T2c  min-conflicts convergence on the stress instance (figure)
T2d  the day-0 schedule (table + Gantt figure)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.stats import fmt_ci, fmt_rate
from tower.csp import FleetCSP, schedule_table
from tower.outputs import header, save_fig, save_json, save_table
from tower.parcels import daily_parcels, make_parcels, stress_parcels

METHODS = [("Backtracking (chronological)", dict(mrv=False, fc=False, lcv=False)),
           ("Backtracking + MRV", dict(mrv=True, fc=False, lcv=False)),
           ("Backtracking + MRV + FC", dict(mrv=True, fc=True, lcv=False)),
           ("Backtracking + MRV + FC + LCV", dict(mrv=True, fc=True, lcv=True)),
           ("Min-conflicts (local search)", None)]


def constraint_table(P):
    s = P.settings
    K = int(s.battery_capacity // s.slot_length)
    rows = [
        ("a", "time window", "earliest(p) <= t <= latest(p)", "unary", "domain"),
        ("b", "special parcels", f"class(p) in capabilities(v); {P.special_classes} only on "
         + ", ".join(f"V{v}" for v in range(P.fleet_size)
                     if any(c in P.capabilities[v] for c in P.special_classes)), "unary", "domain"),
        ("c", "capacity", f"|T(v,t)| <= C = {P.capacity}", "n-ary (count)", "FC + check"),
        ("d", "travel time", f"pairs: cost(d,p)+cost(p,q)+cost(q,d) <= L'; trip: Held-Karp tour "
         f"<= L' = {s.trip_slack:.2f} x {s.slot_length:.0f}", "binary + n-ary", "pair table + check"),
        ("e", "depot charging bays", f"K = {K} driven slots in a row -> next slot charging in a bay; "
         f"<= B = {P.bays} vans charging per slot", "n-ary (per van / slot)", "check"),
        ("f", "tunnel exclusivity (twist)", "same slot, different vans => need(p) and need(q) "
         "disjoint (a tunnel carries one van per slot)", "binary", "FC + check"),
        ("+", "disruptions", "depot outage removes slots; breakdown removes (v, t >= s)", "unary", "domain"),
    ]
    return pd.DataFrame(rows, columns=["rule", "name", "constraint", "arity", "how enforced"])


def run(tower, quick=False):
    header("TASK 2 - Fleet scheduling CSP: backtracking (MRV, FC, LCV) and min-conflicts")
    P, city = tower.project, tower.city
    save_table(constraint_table(P), "T2a_constraints",
               "Task 2: CSP model - variables X_p = (vehicle, slot), constraints (a)-(f)")
    n_runs = 3 if quick else P.settings.csp_seeds
    limit = 100_000
    rows, raw = [], []
    for inst_name in ["daily", "stress"]:
        for label, kw in METHODS:
            res = []
            for k in range(n_runs):
                if inst_name == "daily":
                    ps = daily_parcels(P, city, k)
                else:
                    ps = stress_parcels(P, city) if k == 0 else \
                        make_parcels(P, city, P.stress_parcels, f"stress{k}", named_stops=False)
                csp = FleetCSP(P, city, ps)
                if kw is None:
                    r = csp.min_conflicts(max_steps=50_000, seed=k, time_limit=120)
                else:
                    r = csp.backtracking(**kw, max_assignments=limit, time_limit=60, seed=k)
                ok = r.solved and not csp.violations(r.assignment)
                res.append((r, ok))
                raw.append({"instance": inst_name, "method": label, "run": k, "solved": ok,
                            "assignments": r.assignments_tried, "time_s": r.runtime_s,
                            "status": r.status, "backtracks": r.backtracks})
            rows.append({"instance": f"{inst_name} ({len(ps)} parcels)", "method": label,
                         "solved": fmt_rate(sum(o for _, o in res), len(res)),
                         "assignments tried": fmt_ci([r.assignments_tried for r, _ in res], 0),
                         "backtracks / steps": fmt_ci([r.backtracks if kw is not None else r.steps
                                                       for r, _ in res], 0),
                         "run time (s)": fmt_ci([r.runtime_s for r, _ in res], 3),
                         "status": ",".join(sorted({r.status for r, _ in res}))})
    df = pd.DataFrame(rows)
    save_table(df, "T2b_methods",
               f"Task 2: assignments tried and run time ({n_runs} days / seeds per instance, "
               f"mean +/- 95% CI; backtracking capped at {limit:,} assignments or 60 s; "
               "every reported solution re-checked against all constraints)")
    pd.DataFrame(raw).to_csv(f"{tower_results()}/tables/T2b_methods_raw.csv", index=False)

    # convergence of min-conflicts on the stress instance
    csp = FleetCSP(P, city, stress_parcels(P, city))
    r = csp.min_conflicts(max_steps=50_000, seed=0)
    _fig_conv(r.history)
    # day-0 schedule
    csp0 = FleetCSP(P, city, daily_parcels(P, city, 0))
    r0 = csp0.backtracking()
    sched = pd.DataFrame(schedule_table(csp0, r0.assignment))
    save_table(sched, "T2d_schedule_day0",
               f"Task 2: day-0 schedule found by backtracking+MRV+FC+LCV "
               f"({r0.assignments_tried} assignments, {r0.runtime_s:.3f} s, violations = "
               f"{len(csp0.violations(r0.assignment))})", floatfmt=1)
    _fig_gantt(csp0, r0.assignment, P)
    stress_val = csp.violations(r.assignment) if r.assignment else ["no assignment"]
    save_json({"methods": raw, "stress_mc_conflicts_final": len(stress_val),
               "day0_violations": len(csp0.violations(r0.assignment))}, "t2_summary")
    return df


def tower_results():
    from tower.pconfig import PROJECT_RESULTS
    return PROJECT_RESULTS


def _fig_conv(hist):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(range(len(hist)), hist, color="#d95f02")
    ax.set_xlabel("min-conflicts step")
    ax.set_ylabel("violated constraints")
    ax.grid(alpha=0.3)
    save_fig(fig, "T2c_minconflicts_convergence", "Task 2: min-conflicts on the stress instance")


def _fig_gantt(csp, assignment, P):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    trips = {}
    for pid, val in assignment.items():
        trips.setdefault(val, []).append(pid)
    cols = {"standard": "#9ecae1", "hazmat": "#fdae6b", "fragile": "#bcbddc", "cold_chain": "#a1d99b"}
    for (v, t), ps in trips.items():
        cls = sorted({csp.by_id[p].cls for p in ps})
        col = cols.get(cls[-1] if len(cls) > 1 else cls[0], "#ccc")
        frac = csp.tour_cost(ps) / P.settings.slot_length
        ax.barh(v, frac * 0.95, left=t, color=col, edgecolor="k")
        ax.text(t + 0.03, v, " ".join(map(str, sorted(ps))), va="center", fontsize=5.5)
    for v in range(P.fleet_size):
        viol, ch = csp.charge_events({t for (vv, t) in trips if vv == v}, v)
        for s in ch:
            ax.barh(v, 0.95, left=s, color="none", edgecolor="#2ca02c", hatch="//")
    ax.set_yticks(range(P.fleet_size), [f"V{v} {'+'.join(c for c in P.capabilities[v] if c != 'standard') or 'std'}"
                                        for v in range(P.fleet_size)], fontsize=7)
    ax.set_xticks(range(P.horizon + 1))
    ax.set_xlabel("time slot (bar length = trip time / slot)")
    ax.set_xlim(0, P.horizon)
    ax.invert_yaxis()
    ax.grid(alpha=0.3, axis="x")
    save_fig(fig, "T2d_schedule_gantt", "Task 2: day-0 schedule (hatched = charging in a bay)")
