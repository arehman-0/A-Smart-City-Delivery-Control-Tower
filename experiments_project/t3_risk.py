"""Task 3 experiments - delivery risk (Bayesian network).

T3a  data: >= 2,000 simulated days -> records; the network graph (figure)
T3b  every probability table, estimated by counting (Laplace smoothing)
T3c  exact inference (pgmpy VariableElimination): 6 questions incl. explaining away
T3d  our rejection sampling vs exact, 1,000 and 100,000 samples (30 repetitions each)
T3e  calibration: the network vs held-out simulator frequencies
T3f  risk-aware costs: a route that changes because of the risk (table + map)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.stats import mean_ci
from tower.outputs import header, save_fig, save_json, save_table
from tower.pconfig import experiment_seed
from tower.risk import (CORRIDORS, NODES, PARENTS, STATES, WEATHER, DelayBN, corridor_of,
                        rush_slots, simulate_records)

QUERIES = [
    ("Q1", "Delay", {"Weather": "rain", "RushHour": "yes"},
     "P(delay | rainy rush hour)"),
    ("Q2", "Delay", {"Corridor": "east", "RushHour": "yes", "Weather": "clear"},
     "P(delay | east corridor, rush hour, clear)  - 'is the east corridor risky now?'"),
    ("Q3", "Delay", {"DriverFatigue": "yes", "Corridor": "west", "RushHour": "no"},
     "P(delay | tired driver, west, off-peak)"),
    ("Q4", "Weather", {"Delay": "yes"}, "P(weather | delay)  (diagnostic)"),
    ("Q5a", "Congestion", {"Delay": "yes"}, "P(congestion | delay)"),
    ("Q5b", "Congestion", {"Delay": "yes", "SensorOutage": "yes"},
     "P(congestion | delay, sensor outage)  - EXPLAINING AWAY"),
    ("Q5c", "Congestion", {"Delay": "yes", "DriverFatigue": "yes"},
     "P(congestion | delay, tired driver)  - EXPLAINING AWAY"),
]


def target_state(var):
    return {"Delay": "yes", "Congestion": "high", "Weather": "storm"}.get(var, STATES[var][-1])


def run(tower, quick=False):
    header("TASK 3 - Delivery risk: Bayesian network, exact inference, rejection sampling")
    P, city = tower.project, tower.city
    bn = tower.bn
    n_days = tower.settings.bn_days
    recs = tower.records
    save_table(pd.DataFrame([{"simulated days": n_days, "delivery legs (records)": len(recs),
                              "delay rate": np.mean([r["Delay"] == "yes" for r in recs]),
                              "congestion rate": np.mean([r["Congestion"] == "high" for r in recs]),
                              "outage rate": np.mean([r["SensorOutage"] == "yes" for r in recs]),
                              "fatigue rate": np.mean([r["DriverFatigue"] == "yes" for r in recs]),
                              "nodes": len(NODES), "edges": sum(len(p) for p in PARENTS.values())}]),
               "T3a_data", f"Task 3: simulator runs used to learn the network (>= 2,000 days)")
    _fig_graph(bn, P)

    # ---------------------------------------------------------------- CPTs
    for node in NODES:
        df = pd.DataFrame(bn.cpt_rows(node))
        save_table(df, f"T3b_cpt_{node}", f"Task 3: P({node} | {', '.join(PARENTS[node]) or '-'}) "
                                          f"estimated by counting ({len(recs)} records, Laplace +1)")

    # ---------------------------------------------------------------- exact queries
    qrows = []
    for qid, var, ev, text in QUERIES:
        dist = bn.exact(var, ev)
        qrows.append({"id": qid, "question": text, "evidence": ", ".join(f"{k}={v}" for k, v in ev.items()),
                      "answer": ", ".join(f"{k}: {v:.3f}" for k, v in dist.items())})
    save_table(pd.DataFrame(qrows), "T3c_exact_queries",
               "Task 3: exact inference with pgmpy VariableElimination (Q5a -> Q5b/Q5c: explaining away)")

    # ---------------------------------------------------------------- rejection sampling
    reps = 10 if quick else 30
    srows = []
    rng = np.random.default_rng(experiment_seed("rejection"))
    for qid, var, ev, text in QUERIES:
        exact = bn.exact(var, ev)[target_state(var)]
        for N in (1_000, 100_000):
            est, accs, tms = [], [], []
            for _ in range(reps):
                t0 = time.perf_counter()
                d, acc = bn.rejection_sampling(var, ev, N, rng)
                tms.append(time.perf_counter() - t0)
                est.append(d[target_state(var)])
                accs.append(acc)
            est = np.array(est, dtype=float)
            err = np.abs(est - exact)
            m, h = mean_ci(est[np.isfinite(est)])
            me, he = mean_ci(err[np.isfinite(err)])
            srows.append({"id": qid, "query": f"P({var}={target_state(var)} | ...)", "N": N,
                          "exact": exact, "sampling mean": m, "95% CI": h,
                          "mean |error|": me, "accepted": float(np.mean(accs)),
                          "acceptance %": 100 * float(np.mean(accs)) / N,
                          "ms / run": 1000 * float(np.mean(tms))})
    sdf = pd.DataFrame(srows)
    save_table(sdf, "T3d_sampling_vs_exact",
               f"Task 3: our rejection sampling vs exact inference ({reps} repetitions per N)", floatfmt=4)
    _fig_sampling(sdf)
    # one slow, sample-by-sample run to show the plain algorithm gives the same answer
    t0 = time.perf_counter()
    d_loop, acc_loop = bn.rejection_sampling("Delay", QUERIES[0][2], 1000, rng, vectorised=False)
    loop_ms = 1000 * (time.perf_counter() - t0)

    # ---------------------------------------------------------------- calibration
    held = simulate_records(500 if quick else 1500, P.horizon, P.fleet_size, P.parcels_per_day,
                            city.n, seed=experiment_seed("bn-heldout"), cells=city.free_cells)
    crow = []
    for w in WEATHER:
        for rush in ("no", "yes"):
            for z in CORRIDORS:
                sub = [r for r in held if r["Weather"] == w and r["RushHour"] == rush and r["Corridor"] == z]
                if len(sub) < 20:
                    continue
                crow.append({"weather": w, "rush": rush, "corridor": z, "n": len(sub),
                             "BN P(delay)": bn.p_delay(w, rush == "yes", z),
                             "simulator freq": float(np.mean([r["Delay"] == "yes" for r in sub]))})
    cdf = pd.DataFrame(crow)
    cdf["abs diff"] = (cdf["BN P(delay)"] - cdf["simulator freq"]).abs()
    save_table(cdf, "T3e_calibration", "Task 3: network vs held-out simulator days "
                                       f"(mean abs diff {cdf['abs diff'].mean():.3f})")
    _fig_calibration(cdf)

    # ---------------------------------------------------------------- risk-aware route
    ex = risk_route_example(tower)
    save_table(pd.DataFrame(ex["rows"]), "T3f_risk_route",
               f"Task 3: a route that changes because of the risk (lambda = {P.risk_lambda}, "
               f"{ex['weather']}, slot {ex['slot']}{' rush hour' if ex['rush'] else ''})", floatfmt=1)
    save_json({"queries": qrows, "sampling": srows, "loop_check": {"dist": d_loop, "accepted": acc_loop,
               "ms": loop_ms}, "calibration_mae": float(cdf["abs diff"].mean()),
               "route_example": ex["rows"]}, "t3_summary")
    return {"queries": qrows}


def risk_route_example(tower, weather="rain"):
    """Find the stop whose depot route changes most when risk-aware costs are used."""
    P, city = tower.project, tower.city
    rush = sorted(rush_slots(P.horizon))
    slot = rush[0]
    risk = tower.riskmap.multiplier(weather, slot)
    best = None
    cands = list(city.world.stops) + city.free_cells[::23]
    for goal in cands:
        a = city.plan(city.depot, [goal])
        b = city.plan(city.depot, [goal], risk=risk)
        if not (a.found and b.found):
            continue
        diff = len(set(a.cells) ^ set(b.cells))
        if best is None or diff > best[0]:
            best = (diff, goal, a, b)
    _diff, goal, a, b = best
    rows = []
    for name, r in [("plain costs (C1)", a), ("risk-aware costs (C2)", b)]:
        crossed = [corridor_of(c, city.n) for c in r.cells]
        p_exp = np.mean([tower.riskmap.p_by_corridor(weather, slot)[z] for z in crossed])
        rows.append({"route": name, "goal": str(goal), "nominal cost": city.path_cost(r.cells),
                     "risk-aware cost": city.path_cost(r.cells, risk), "steps": len(r.actions),
                     "mean P(delay) on route": p_exp,
                     "corridors": ",".join(sorted(set(crossed)))})
    _fig_route(tower, a, b, goal, weather, slot)
    return {"rows": rows, "weather": weather, "slot": slot, "rush": slot in rush_slots(P.horizon),
            "goal": goal}


# ----------------------------------------------------------------------------- figures
def _fig_graph(bn, P):
    import matplotlib.pyplot as plt
    pos = {"Weather": (0.15, 0.85), "RushHour": (0.5, 0.85), "Corridor": (0.85, 0.85),
           "SensorOutage": (0.12, 0.5), "Congestion": (0.5, 0.5), "DriverFatigue": (0.85, 0.5),
           "Delay": (0.5, 0.13)}
    label = {"SensorOutage": "SensorOutage\n(extra cause 1)", "DriverFatigue": "DriverFatigue\n(extra cause 2)"}
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for c in NODES:
        for p in PARENTS[c]:
            ax.annotate("", xy=pos[c], xytext=pos[p],
                        arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.3,
                                        shrinkA=26, shrinkB=26))
    for n, (x, y) in pos.items():
        ax.text(x, y, label.get(n, n) + f"\n{'/'.join(STATES[n]) if len(STATES[n]) < 4 else f'{len(STATES[n])} states'}",
                ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.5", fc="#fde0dd" if n == "Delay" else "#deebf7", ec="#333"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    save_fig(fig, "T3a_bn_graph", "Task 3: our Bayesian network (7 nodes, 8 edges)")


def _fig_sampling(sdf):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ids = list(dict.fromkeys(sdf["id"]))
    x = np.arange(len(ids))
    ex = [sdf[(sdf.id == i)].iloc[0]["exact"] for i in ids]
    ax.scatter(x, ex, marker="_", s=400, color="k", label="exact (pgmpy)", zorder=3)
    for j, (N, col) in enumerate([(1000, "#d95f02"), (100000, "#1b9e77")]):
        sub = sdf[sdf.N == N]
        ax.errorbar(x + (j - 0.5) * 0.25, sub["sampling mean"], yerr=sub["95% CI"], fmt="o",
                    color=col, capsize=3, label=f"rejection sampling N={N:,}")
    ax.set_xticks(x, ids)
    ax.set_ylabel("probability")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save_fig(fig, "T3d_sampling_vs_exact", "Task 3: rejection sampling vs exact inference")


def _fig_calibration(cdf):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.scatter(cdf["simulator freq"], cdf["BN P(delay)"], s=np.sqrt(cdf["n"]) * 2, alpha=0.7)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("held-out simulator frequency")
    ax.set_ylabel("network P(delay)")
    ax.grid(alpha=0.3)
    save_fig(fig, "T3e_calibration", "Task 3: calibration")


def _fig_route(tower, a, b, goal, weather, slot):
    import matplotlib.pyplot as plt
    from src.render import draw_world
    city = tower.city
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    draw_world(city.world, ax=ax, show_stamp=False)
    pm = tower.riskmap.p_map(weather, slot)
    ax.imshow(pm, cmap="Reds", alpha=0.30, vmin=0, vmax=1, zorder=2)
    for r, col, lab in [(a, "#1f78b4", "plain cost (C1)"), (b, "#e31a1c", "risk-aware (C2)")]:
        seg = [r.cells[0]]
        first = True
        for p_, q_ in zip(r.cells[:-1], r.cells[1:]):
            if abs(p_[0] - q_[0]) + abs(p_[1] - q_[1]) > 1:          # teleport: dashed jump
                ax.plot([c[1] for c in seg], [c[0] for c in seg], color=col, lw=2.6, zorder=6,
                        label=lab if first else None)
                ax.plot([p_[1], q_[1]], [p_[0], q_[0]], color=col, lw=1.4, ls="--", zorder=6)
                first, seg = False, [q_]
            else:
                seg.append(q_)
        ax.plot([c[1] for c in seg], [c[0] for c in seg], color=col, lw=2.6, zorder=6,
                label=lab if first else None)
    ax.scatter(goal[1], goal[0], marker="P", s=200, c="#ff7f00", edgecolors="k", zorder=8, label="goal")
    ax.legend(loc="lower right", fontsize=8)
    save_fig(fig, "T3f_risk_route", f"Task 3: route change under risk ({weather}, slot {slot}; red = P(delay))")
