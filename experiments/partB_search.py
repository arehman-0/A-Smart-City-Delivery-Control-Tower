"""Part B - Route planning experiments.

B1  all six algorithms (full tour + a single-leg sub-problem)
B2  heuristic comparison (ours vs baselines): nodes, runtime, peak memory, cost
B3  admissibility (exact h* for EVERY reachable state) + empirical consistency
B4  inadmissible-but-faster variants and their optimality gap
B5  IDS vs A* under a memory limit (path-based cycle check)
"""
from __future__ import annotations

import heapq
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.heuristics import HEURISTIC_LABELS, HeuristicFactory
from src.outputs import header, log, save_fig, save_json, save_table
from src.problem import DeliveryProblem
from src.render import draw_world
from src.scenarios import generate_scenarios
from src import search
from src.stats import fmt_ci, mean_ci

COMPARE_H = ["zero", "manhattan", "farthest", "manhattan_tunnel", "tdm"]


def _row(name, r, extra=None):
    d = {"algorithm": name, "found": r.found, "status": r.status,
         "cost": r.cost if r.found else float("nan"), "steps": r.steps if r.found else 0,
         "expanded": r.expanded, "peak_stored": r.peak_stored,
         "peak_KB": round(r.peak_mem_kb, 1), "runtime_ms": round(1e3 * r.runtime_s, 2)}
    if extra:
        d.update(extra)
    return d


# =========================================================================== B1
def b1_algorithms(world, quick):
    full = DeliveryProblem(world)
    hf = HeuristicFactory(full)
    h = hf.make("tdm")
    rows = []
    for name, fn in [("BFS", lambda: search.run("bfs", full, measure_memory=True)),
                     ("UCS", lambda: search.run("ucs", full, measure_memory=True)),
                     ("Greedy (h_TDM)", lambda: search.run("greedy", full, h, measure_memory=True)),
                     ("A* (h_TDM)", lambda: search.run("astar", full, h, measure_memory=True)),
                     ("DLS (l=40)", lambda: search.run("dls:40", full, measure_memory=True,
                                                       node_budget=200_000)),
                     ("IDS", lambda: search.run("ids", full, measure_memory=True,
                                                node_budget=300_000 if not quick else 60_000))]:
        r = fn()
        rows.append(_row(name, r, {"problem": "full tour (6 stops, C=3)"}))
    # single leg: depot -> nearest stop
    d0 = hf.D
    k = int(np.argmin([d0[j][full.initial[0]] for j in range(full.N)]))
    leg = DeliveryProblem(world, subset=[k])
    hl = HeuristicFactory(leg).make("tdm")
    for name, fn in [("BFS", lambda: search.run("bfs", leg, measure_memory=True)),
                     ("UCS", lambda: search.run("ucs", leg, measure_memory=True)),
                     ("DLS (l=12)", lambda: search.run("dls:12", leg, measure_memory=True)),
                     ("IDS", lambda: search.run("ids", leg, measure_memory=True)),
                     ("Greedy (h_TDM)", lambda: search.run("greedy", leg, hl, measure_memory=True)),
                     ("A* (h_TDM)", lambda: search.run("astar", leg, hl, measure_memory=True))]:
        r = fn()
        rows.append(_row(name, r, {"problem": f"single leg: depot -> stop {k + 1}"}))
    df = pd.DataFrame(rows)[["problem", "algorithm", "found", "status", "cost", "steps", "expanded",
                             "peak_stored", "peak_KB", "runtime_ms"]]
    save_table(df, "B1_algorithms", "Part B: all six from-scratch algorithms on our instance")
    # route figure
    r = search.astar(full, h)
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    draw_world(world, ax, route=full.path_cells(r.states), show_stamp=False,
               title=f"Optimal tour (A* + h_TDM): cost {r.cost:g}, {r.steps} moves, "
                     f"order {full.delivery_order(r.states)}")
    save_fig(fig, "B_optimal_route")
    return df, r


# =========================================================================== B2
def b2_heuristics(world, scenarios):
    rows, scen_rows = [], []
    p = DeliveryProblem(world)
    hf = HeuristicFactory(p)
    for hn in COMPARE_H:
        r = search.run("astar", p, hf.make(hn), measure_memory=True)
        rows.append({"heuristic": HEURISTIC_LABELS[hn], "h(start)": hf.make(hn)(p.initial),
                     "cost": r.cost, "expanded": r.expanded, "peak_stored": r.peak_stored,
                     "peak_KB": round(r.peak_mem_kb, 1), "runtime_ms": round(1e3 * r.runtime_s, 1)})
    df = pd.DataFrame(rows)
    save_table(df, "B2a_heuristics_instance", "Part B: A* with each heuristic on our instance")
    per = {hn: {"cost": [], "expanded": [], "runtime_ms": [], "peak": [], "optimal": []} for hn in COMPARE_H}
    for w in scenarios:
        ps = DeliveryProblem(w)
        hfs = HeuristicFactory(ps)
        costs = {}
        for hn in COMPARE_H:
            r = search.astar(ps, hfs.make(hn))
            costs[hn] = r.cost
            per[hn]["cost"].append(r.cost); per[hn]["expanded"].append(r.expanded)
            per[hn]["runtime_ms"].append(1e3 * r.runtime_s); per[hn]["peak"].append(r.peak_stored)
        for hn in COMPARE_H:
            per[hn]["optimal"].append(abs(costs[hn] - costs["zero"]) < 1e-6)
    for hn in COMPARE_H:
        v = per[hn]
        scen_rows.append({"heuristic": HEURISTIC_LABELS[hn], "nodes expanded": fmt_ci(v["expanded"], 0),
                          "runtime ms": fmt_ci(v["runtime_ms"], 1), "peak stored": fmt_ci(v["peak"], 0),
                          "cost": fmt_ci(v["cost"], 1), "optimal %": round(100 * np.mean(v["optimal"]), 1),
                          "speed-up vs UCS": round(np.mean(per["zero"]["expanded"]) / np.mean(v["expanded"]), 1)})
    sdf = pd.DataFrame(scen_rows)
    save_table(sdf, "B2b_heuristics_scenarios",
               f"Part B: heuristics over {len(scenarios)} seeded scenarios (mean ± 95% CI)")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = [HEURISTIC_LABELS[h].replace(" (baseline", "\n(baseline") for h in COMPARE_H]
    means = [mean_ci(per[h]["expanded"]) for h in COMPARE_H]
    ax.bar(range(len(COMPARE_H)), [m for m, _ in means], yerr=[e for _, e in means], capsize=4,
           color=["#999", "#e6550d", "#fdae6b", "#fd8d3c", "#31a354"])
    ax.set_yscale("log"); ax.set_ylabel("nodes expanded (log)")
    ax.set_xticks(range(len(COMPARE_H))); ax.set_xticklabels(labels, fontsize=7)
    save_fig(fig, "B_heuristic_nodes", f"A* nodes expanded, {len(scenarios)} scenarios (95% CI)")
    return df, sdf, per


# =========================================================================== B3
def exact_h_star(problem):
    """Enumerate every reachable state, then multi-source Dijkstra from all goal states on
    the reversed state graph -> exact cost-to-go h*(s) for every state."""
    start = problem.initial
    index = {start: 0}
    states = [start]
    rev = [[]]
    edges = []
    q = 0
    while q < len(states):
        s = states[q]
        for _a, t, c in problem.successors(s):
            j = index.get(t)
            if j is None:
                j = len(states); index[t] = j; states.append(t); rev.append([])
            rev[j].append((q, c))
            edges.append((q, j, c))
        q += 1
    hstar = [float("inf")] * len(states)
    pq = []
    for j, s in enumerate(states):
        if problem.is_goal(s):
            hstar[j] = 0.0
            pq.append((0.0, j))
    heapq.heapify(pq)
    while pq:
        d, u = heapq.heappop(pq)
        if d > hstar[u]:
            continue
        for v, c in rev[u]:
            nd = d + c
            if nd < hstar[v]:
                hstar[v] = nd
                heapq.heappush(pq, (nd, v))
    return states, hstar, edges


def b3_admissibility(world):
    p = DeliveryProblem(world)
    hf = HeuristicFactory(p)
    states, hstar, edges = exact_h_star(p)
    log(f"B3: exact h* computed for {len(states):,} reachable states and {len(edges):,} edges")
    rows = []
    names = ["manhattan", "manhattan_tunnel", "farthest", "tdm", "tdm_no_mst", "tdm_no_capacity",
             "tdm_no_oracle", "tdm_no_tunnel", "sum"]
    for hn in names:
        h = hf.make(hn)
        hv = [h(s) for s in states]
        over = [(hv[i] - hstar[i]) for i in range(len(states)) if np.isfinite(hstar[i]) and hv[i] > hstar[i] + 1e-9]
        ratio = [hv[i] / hstar[i] for i in range(len(states)) if np.isfinite(hstar[i]) and hstar[i] > 0 and np.isfinite(hv[i])]
        viol = sum(1 for (i, j, c) in edges if np.isfinite(hv[j]) and hv[i] > c + hv[j] + 1e-9)
        rows.append({"heuristic": HEURISTIC_LABELS[hn], "states": len(states),
                     "overestimates": len(over), "overestimate %": round(100 * len(over) / len(states), 3),
                     "max overestimate": max(over) if over else 0.0,
                     "admissible": "yes" if not over else "NO",
                     "mean h/h*": round(float(np.mean(ratio)), 3),
                     "edges": len(edges), "consistency viol.": viol,
                     "consistent": "yes" if viol == 0 else "NO"})
    df = pd.DataFrame(rows)
    save_table(df, "B3_admissibility_consistency",
               "Part B: exact admissibility (h <= h* on ALL reachable states) and consistency on ALL edges")
    return df, len(states)


# =========================================================================== B4
def b4_inadmissible(world, scenarios):
    p = DeliveryProblem(world)
    hf = HeuristicFactory(p)
    h = hf.make("tdm")
    opt = search.astar(p, h)
    rows = []
    variants = [("A* (h_TDM, w=1)", lambda pp, hh, hs: search.astar(pp, hh)),
                ("WA* w=1.25", lambda pp, hh, hs: search.astar(pp, hh, weight=1.25)),
                ("WA* w=1.5", lambda pp, hh, hs: search.astar(pp, hh, weight=1.5)),
                ("WA* w=2", lambda pp, hh, hs: search.astar(pp, hh, weight=2)),
                ("WA* w=3", lambda pp, hh, hs: search.astar(pp, hh, weight=3)),
                ("WA* w=5", lambda pp, hh, hs: search.astar(pp, hh, weight=5)),
                ("A* + h_sum (inadmissible)", lambda pp, hh, hs: search.astar(pp, hs)),
                ("Greedy (h_TDM)", lambda pp, hh, hs: search.greedy(pp, hh))]
    hs = hf.make("sum")
    for name, fn in variants:
        r = fn(p, h, hs)
        rows.append({"variant": name, "cost": r.cost, "gap %": round(100 * (r.cost - opt.cost) / opt.cost, 2),
                     "expanded": r.expanded, "runtime_ms": round(1e3 * r.runtime_s, 2),
                     "node saving %": round(100 * (1 - r.expanded / opt.expanded), 1),
                     "order": "-".join(map(str, p.delivery_order(r.states)))})
    df = pd.DataFrame(rows)
    save_table(df, "B4a_inadmissible_instance",
               f"Part B: inadmissible but faster variants on our instance (optimal = {opt.cost:g})")
    # scenarios
    agg = {name: {"gap": [], "exp": []} for name, _ in variants}
    worst = (0.0, None, None)
    for si, w in enumerate(scenarios):
        ps = DeliveryProblem(w)
        hfs = HeuristicFactory(ps)
        hh, hhs = hfs.make("tdm"), hfs.make("sum")
        o = search.astar(ps, hh)
        for name, fn in variants:
            r = fn(ps, hh, hhs)
            gap = 100 * (r.cost - o.cost) / o.cost
            agg[name]["gap"].append(gap); agg[name]["exp"].append(r.expanded)
            if name == "WA* w=2" and gap > worst[0]:
                worst = (gap, si, (r.cost, o.cost, r.expanded, o.expanded))
    sdf = pd.DataFrame([{"variant": n, "gap % (mean ± CI)": fmt_ci(v["gap"], 2),
                         "max gap %": round(max(v["gap"]), 2),
                         "worse plans": f"{sum(g > 1e-9 for g in v['gap'])}/{len(v['gap'])}",
                         "expanded (mean ± CI)": fmt_ci(v["exp"], 0)} for n, v in agg.items()])
    save_table(sdf, "B4b_inadmissible_scenarios",
               f"Part B: optimality gap of inadmissible variants over {len(scenarios)} scenarios")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for n, v in agg.items():
        ax.scatter(np.mean(v["exp"]), np.mean(v["gap"]), s=50)
        ax.annotate(n, (np.mean(v["exp"]), np.mean(v["gap"])), fontsize=7, xytext=(4, 3),
                    textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("mean nodes expanded (log)"); ax.set_ylabel("mean optimality gap (%)")
    ax.grid(alpha=.3)
    save_fig(fig, "B_inadmissible_tradeoff", "Speed vs plan quality (inadmissible variants)")
    return df, sdf, worst


# =========================================================================== B5
def b5_memory(world, scenarios, quick):
    """Single-stop legs of increasing depth: A* (weak heuristic) under node caps vs IDS."""
    legs = []
    for w in [world] + scenarios:
        for k in range(len(w.stops)):
            p = DeliveryProblem(w, subset=[k])
            b = search.bfs(p)
            if b.found and 4 <= b.steps <= (12 if quick else 15):
                legs.append((b.steps, w, k, p))
    legs.sort(key=lambda x: x[0])
    picked, seen = [], set()
    for L in legs:
        if L[0] not in seen:
            picked.append(L); seen.add(L[0])
    caps = [64, 128, 256]
    rows = []
    for depth, w, k, p in picked:
        hfp = HeuristicFactory(p)
        hw = hfp.make("manhattan_tunnel")
        a_full = search.run("astar", p, hw, measure_memory=True)
        it = search.run("ids", p, measure_memory=True, node_budget=3_000_000)
        it_nc = search.ids(p, node_budget=300_000, cycle_check=False)
        row = {"BFS depth": depth, "A* expanded": a_full.expanded, "A* peak stored": a_full.peak_stored,
               "A* peak KB": round(a_full.peak_mem_kb, 1), "A* cost": a_full.cost}
        for cap in caps:
            rc = search.astar(p, hw, max_nodes=cap)
            row[f"A* cap {cap}"] = "ok" if rc.found else "FAIL"
        row.update({"IDS expanded": it.expanded, "IDS peak stored": it.peak_stored,
                    "IDS peak KB": round(it.peak_mem_kb, 1), "IDS cost": it.cost if it.found else float("nan"),
                    "IDS ms": round(1e3 * it.runtime_s, 1), "on-path prunes": it.extra.get("pruned_on_path", 0),
                    "IDS no-check expanded": it_nc.expanded if it_nc.found else f">{it_nc.expanded}"})
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df, "B5_ids_vs_astar_memory",
               "Part B: IDS (path-based cycle check, O(bd) memory) vs A* under node-memory caps")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4))
    axs[0].plot(df["BFS depth"], df["A* expanded"], "o-", label="A* (tunnel-aware Manhattan)")
    axs[0].plot(df["BFS depth"], df["IDS expanded"], "s-", label="IDS (on-path check)")
    axs[0].set_yscale("log"); axs[0].set_xlabel("solution depth"); axs[0].set_ylabel("nodes expanded")
    axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
    axs[1].plot(df["BFS depth"], df["A* peak stored"], "o-", label="A* stored nodes")
    axs[1].plot(df["BFS depth"], df["IDS peak stored"], "s-", label="IDS stored nodes")
    for cap in caps:
        axs[1].axhline(cap, ls=":", color="grey")
    axs[1].set_xlabel("solution depth"); axs[1].set_ylabel("peak stored nodes")
    axs[1].legend(fontsize=7); axs[1].grid(alpha=.3)
    save_fig(fig, "B_ids_vs_astar", "IDS trades time for memory")
    # full problem under a cap
    full = DeliveryProblem(world)
    h = HeuristicFactory(full).make("tdm")
    unc = search.astar(full, h)
    capped = search.astar(full, h, max_nodes=unc.peak_stored // 2)
    ids_full = search.ids(full, node_budget=150_000 if quick else 600_000)
    extra = {"full_astar_peak": unc.peak_stored, "full_astar_cap": unc.peak_stored // 2,
             "full_astar_capped_status": capped.status, "full_ids_status": ids_full.status,
             "full_ids_depth_reached": ids_full.extra.get("depth"), "full_ids_expanded": ids_full.expanded}
    log(f"B5 full tour: A* peak {unc.peak_stored} nodes; with cap {unc.peak_stored // 2}: {capped.status}; "
        f"IDS: {ids_full.status} at depth {ids_full.extra.get('depth')} after {ids_full.expanded:,} expansions "
        f"(optimal tour needs {unc.steps} moves)")
    return df, extra


def run(world, settings, quick=False):
    header("PART B - Route planning")
    n_s = 10 if quick else settings.n_scenarios
    scenarios = generate_scenarios(world, n_s, tag="partB")
    b1, opt = b1_algorithms(world, quick)
    b2, b2s, _per = b2_heuristics(world, scenarios)
    b3, n_states = b3_admissibility(world)
    b4, b4s, worst = b4_inadmissible(world, scenarios)
    b5, b5x = b5_memory(world, scenarios[: (4 if quick else 12)], quick)
    summary = {"optimal_cost": opt.cost, "optimal_steps": opt.steps, "optimal_expanded": opt.expanded,
               "reachable_states": n_states, "wa2_worst_case": worst, **b5x}
    save_json(summary, "partB_summary")
    return summary
