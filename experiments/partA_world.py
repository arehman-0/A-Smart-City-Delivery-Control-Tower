"""Part A - World model, vectorised cost map benchmark, PEAS, environment, reflex-agent test."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.outputs import header, log, save_fig, save_json, save_table
from src.peas import AGENT_TYPE, environment_classification, peas
from src.problem import DeliveryProblem
from src.render import draw_world
from src.scenarios import generate_scenarios
from src.world import DIRS, benchmark_cost_map


def reflex_agent(world, max_steps=600, seed=0):
    """Simple reflex agent: 'move to the neighbour closest (Manhattan) to the nearest
    undelivered stop; if the van is empty go to the depot'.  No memory, no planning."""
    rng = np.random.default_rng(seed)
    p = DeliveryProblem(world)
    i, mask, load = p.initial
    cost = 0.0
    visits = {}
    for step in range(max_steps):
        cell = world.cell(i)
        U = [k for k in range(p.N) if not (mask >> k) & 1]
        if not U:
            return True, cost, step, 0
        targets = [world.depot] if load == 0 else [world.stops[k] for k in U]
        tgt = min(targets, key=lambda t: abs(t[0] - cell[0]) + abs(t[1] - cell[1]))
        succ = p.successors((i, mask, load))
        if not succ:
            break
        best = min(succ, key=lambda x: (abs(world.cell(x[1][0])[0] - tgt[0]) +
                                         abs(world.cell(x[1][0])[1] - tgt[1]), rng.random()))
        _a, (i, mask, load), c = best
        cost += c
        visits[i] = visits.get(i, 0) + 1
    return False, cost, max_steps, max(visits.values()) if visits else 0


def run(world, settings, quick=False):
    header("PART A - World model and agent formalisation")
    # ---------------- instance figure
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    draw_world(world, ax, title=f"Instance {world.inst['instance_id']}: {world.n}x{world.n}, "
                                f"{world.adversary}, slip {world.slip}, twists: tunnels + one-way + capacity",
               show_stamp=False)
    save_fig(fig, "A_instance_map")
    # ---------------- vectorised benchmark
    rows = benchmark_cost_map(world, repeats=10 if quick else 40, scales=(1, 2, 4) if quick else (1, 2, 4, 8, 16))
    df = pd.DataFrame(rows)
    df_show = df.rename(columns={"costmap_loop_ms": "loop ms", "costmap_vec_ms": "NumPy ms",
                                 "costmap_speedup": "speed-up", "legal_loop_ms": "legal loop ms",
                                 "legal_vec_ms": "legal NumPy ms", "legal_speedup": "legal speed-up"})
    save_table(df_show.round(3), "A1_vectorised_benchmark",
               "Part A: cost map and legal-move masks, vectorised NumPy vs pure-Python loops (median)")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(df["cells"], df["costmap_speedup"], "o-", label="cost map")
    ax.plot(df["cells"], df["legal_speedup"], "s-", label="legal-move masks (one-way aware)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("grid cells (instance tiled k x k)"); ax.set_ylabel("speed-up (loop / NumPy)")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    save_fig(fig, "A_vectorised_speedup", "Vectorised world model speed-up")
    # ---------------- PEAS + environment
    save_table(pd.DataFrame(peas(world), columns=["PEAS", "Description"]), "A2_peas",
               "Part A: PEAS description of our delivery agent")
    save_table(pd.DataFrame(environment_classification(world),
                            columns=["Property", "Our environment", "Justification (twists)"]),
               "A3_environment", "Part A: environment classification")
    log("Agent type: " + AGENT_TYPE)
    # ---------------- reflex agent fails
    scen = [world] + generate_scenarios(world, 10 if quick else 30, tag="reflex")
    res = [reflex_agent(w, seed=i) for i, w in enumerate(scen)]
    ok = sum(r[0] for r in res)
    from src.heuristics import HeuristicFactory
    from src.search import astar
    plan_ok, plan_visits = 0, []
    for w in scen:
        pr = DeliveryProblem(w)
        r = astar(pr, HeuristicFactory(pr).make("tdm"))
        plan_ok += r.found
        cnt = {}
        for s in r.states:
            cnt[s[0]] = cnt.get(s[0], 0) + 1
        plan_visits.append(max(cnt.values()))
    rf = pd.DataFrame([{"agent": "simple reflex (greedy Manhattan)", "scenarios": len(scen),
                        "completed": ok, "success %": round(100 * ok / len(scen), 1),
                        "median max visits to one cell": float(np.median([r[3] for r in res]))},
                       {"agent": "utility-based (A* + h_TDM)", "scenarios": len(scen),
                        "completed": plan_ok, "success %": round(100 * plan_ok / len(scen), 1),
                        "median max visits to one cell": float(np.median(plan_visits))}])
    save_table(rf, "A4_reflex_vs_planner", "Part A: why a simple reflex agent fails (loops at one-way / dead ends)")
    save_json({"benchmark": rows, "reflex_success": ok, "reflex_n": len(scen),
               "describe": world.describe()}, "partA_summary")
    return df
