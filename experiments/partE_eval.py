"""Part E - Evaluation over >= 30 seeded scenarios per configuration.

E1  algorithms (mean ± 95% CI)
E2  ablation of our heuristic (remove one component at a time)
E3  twist ablation (what each twist does to cost and search effort)
E4  failure analysis (search, game, LLM)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR, TWIST_CAPACITY, TWIST_ONEWAY, TWIST_TUNNELS, Settings
from src.heuristics import HEURISTIC_LABELS, HeuristicFactory
from src.outputs import header, log, save_fig, save_json, save_table
from src.problem import DeliveryProblem
from src.scenarios import generate_scenarios, world_with
from src import search
from src.stats import fmt_ci, mean_ci
from src.world import World


def e1_algorithms(scenarios):
    algs = [("BFS", lambda p, h: search.bfs(p)), ("UCS", lambda p, h: search.ucs(p)),
            ("Greedy (h_TDM)", lambda p, h: search.greedy(p, h)), ("A* (h_TDM)", lambda p, h: search.astar(p, h)),
            ("WA* w=2 (h_TDM)", lambda p, h: search.astar(p, h, weight=2))]
    agg = {a: {"cost": [], "exp": [], "ms": [], "peak": [], "opt": [], "gap": []} for a, _ in algs}
    for w in scenarios:
        p = DeliveryProblem(w)
        h = HeuristicFactory(p).make("tdm")
        res = {a: fn(p, h) for a, fn in algs}
        opt = res["UCS"].cost
        for a, r in res.items():
            agg[a]["cost"].append(r.cost); agg[a]["exp"].append(r.expanded)
            agg[a]["ms"].append(1e3 * r.runtime_s); agg[a]["peak"].append(r.peak_stored)
            agg[a]["opt"].append(abs(r.cost - opt) < 1e-6); agg[a]["gap"].append(100 * (r.cost - opt) / opt)
    df = pd.DataFrame([{"algorithm": a, "cost": fmt_ci(v["cost"], 1), "gap %": fmt_ci(v["gap"], 2),
                        "optimal %": round(100 * np.mean(v["opt"]), 1),
                        "nodes expanded": fmt_ci(v["exp"], 0), "peak stored": fmt_ci(v["peak"], 0),
                        "runtime ms": fmt_ci(v["ms"], 1)} for a, v in agg.items()])
    save_table(df, "E1_algorithms_scenarios",
               f"Part E: search algorithms over {len(scenarios)} seeded scenarios (mean ± 95% CI)")
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    names = list(agg)
    m = [mean_ci(agg[a]["ms"]) for a in names]
    ax.bar(range(len(names)), [x for x, _ in m], yerr=[e for _, e in m], capsize=4, color="#3182bd")
    ax.set_yscale("log"); ax.set_ylabel("runtime ms (log)"); ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7)
    save_fig(fig, "E_algorithm_runtime", f"Runtime over {len(scenarios)} scenarios (95% CI)")
    return df, agg


def e2_ablation(scenarios):
    names = ["tdm", "tdm_no_mst", "tdm_no_capacity", "tdm_no_oracle", "tdm_no_tunnel", "farthest"]
    agg = {h: {"exp": [], "ms": [], "opt": [], "ratio": [], "gap": []} for h in names}
    for w in scenarios:
        p = DeliveryProblem(w)
        hf = HeuristicFactory(p)
        ref = search.astar(p, hf.make("tdm"))
        for hn in names:
            h = hf.make(hn)
            r = ref if hn == "tdm" else search.astar(p, h)
            agg[hn]["exp"].append(r.expanded); agg[hn]["ms"].append(1e3 * r.runtime_s)
            agg[hn]["opt"].append(abs(r.cost - ref.cost) < 1e-6)
            agg[hn]["gap"].append(100 * (r.cost - ref.cost) / ref.cost)
            agg[hn]["ratio"].append(h(p.initial) / ref.cost)
    df = pd.DataFrame([{"heuristic": HEURISTIC_LABELS[h], "h(s0)/C*": fmt_ci(v["ratio"], 3),
                        "nodes expanded": fmt_ci(v["exp"], 0), "runtime ms": fmt_ci(v["ms"], 1),
                        "optimal %": round(100 * np.mean(v["opt"]), 1),
                        "x more nodes than full": round(np.mean(v["exp"]) / np.mean(agg["tdm"]["exp"]), 2)}
                       for h, v in agg.items()])
    save_table(df, "E2_heuristic_ablation",
               f"Part E: ablation of h_TDM - remove one component ({len(scenarios)} scenarios, mean ± 95% CI)")
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    m = [mean_ci(agg[h]["exp"]) for h in names]
    ax.bar(range(len(names)), [x for x, _ in m], yerr=[e for _, e in m], capsize=4,
           color=["#31a354", "#a1d99b", "#a1d99b", "#a1d99b", "#fc9272", "#bdbdbd"])
    ax.set_yscale("log"); ax.set_ylabel("nodes expanded (log)")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([HEURISTIC_LABELS[h].replace("h_TDM - ", "- ") for h in names], fontsize=7, rotation=12)
    save_fig(fig, "E_ablation", "Heuristic ablation (95% CI)")
    return df, agg


def e3_twists(world, scenarios):
    from config import load_instance
    inst, grid = load_instance()
    variants = [("no twists", {TWIST_TUNNELS: False, TWIST_ONEWAY: False, TWIST_CAPACITY: False}),
                ("tunnels only", {TWIST_TUNNELS: True, TWIST_ONEWAY: False, TWIST_CAPACITY: False}),
                ("one-way only", {TWIST_TUNNELS: False, TWIST_ONEWAY: True, TWIST_CAPACITY: False}),
                ("capacity only (ours)", {TWIST_TUNNELS: False, TWIST_ONEWAY: False, TWIST_CAPACITY: True}),
                ("all three twists", {TWIST_TUNNELS: True, TWIST_ONEWAY: True, TWIST_CAPACITY: True})]
    rows = []
    for name, tw in variants:
        s = copy.deepcopy(world.settings)
        s.twists_enabled = tw
        s.start, s.stop_overrides = None, {}
        base = World(inst, grid, s)
        costs, exps, states = [], [], []
        for sc in scenarios:
            try:
                w = world_with(base, sc.start, sc.stops)
            except ValueError:
                continue
            p = DeliveryProblem(w)
            r = search.astar(p, HeuristicFactory(p).make("tdm"))
            costs.append(r.cost); exps.append(r.expanded); states.append(r.steps)
        rows.append({"variant": name, "scenarios": len(costs), "optimal cost": fmt_ci(costs, 1),
                     "moves": fmt_ci(states, 1), "A* nodes": fmt_ci(exps, 0)})
    df = pd.DataFrame(rows)
    save_table(df, "E3_twist_ablation", "Part E: effect of each twist on the optimal plan (A* + h_TDM)")
    return df


def e4_failures(partB, partC, partD_path):
    rows = []
    rows.append({"component": "Search (IDS)", "failure": "full tour unreachable for IDS",
                 "evidence": f"node budget hit at depth {partB.get('full_ids_depth_reached')} "
                             f"after {partB.get('full_ids_expanded', 0):,} expansions; optimal tour has "
                             f"{partB.get('optimal_steps')} moves",
                 "cause": "branching ~3, depth ~100: b^d is astronomically large; only on-path cycle check"})
    rows.append({"component": "Search (A* under memory cap)", "failure": "memory_limit",
                 "evidence": f"A* needs {partB.get('full_astar_peak')} stored nodes; cap "
                             f"{partB.get('full_astar_cap')} -> {partB.get('full_astar_capped_status')}",
                 "cause": "A* keeps the whole frontier + explored set"})
    if partB.get("wa2_worst_case") and partB["wa2_worst_case"][1] is not None:
        g, si, (c, o, e1, e0) = partB["wa2_worst_case"]
        rows.append({"component": "Search (WA* w=2)", "failure": "worse plan",
                     "evidence": f"scenario {si}: cost {c:g} vs optimal {o:g} (+{g:.2f}%), {e1} vs {e0} nodes",
                     "cause": "inflated h prefers deep nodes; terminates before proving optimality"})
    if partC:
        rows.append({"component": "Game (Alpha-Beta vs chaser)", "failure": "capture (loss)",
                     "evidence": f"{partC['loss_after_slip']}/{partC['losses']} losses happened <= 2 steps after a slip",
                     "cause": "game search assumes deterministic moves; a slip lands the van next to the rival"})
        rows.append({"component": "Game (Alpha-Beta vs chaser)", "failure": "draw (stalemate)",
                     "evidence": "chaser patrols next to a stop; van keeps safe distance until the step limit",
                     "cause": "horizon effect: depth-limited search never sees the delivery reward behind the rival"})
    if partD_path and os.path.exists(partD_path):
        with open(partD_path, encoding="utf-8") as f:
            d = json.load(f)
        for s in d.get("summary", []):
            if s["agent"].startswith("LLM") and (s["wrong_tool"] or s["invented_args"] or s["ignored_constr"]):
                rows.append({"component": f"LLM {s['agent'][4:]}", "failure": "dispatcher errors",
                             "evidence": f"success {s['succ_n']}; wrong tool {s['wrong_tool']}, invented args "
                                         f"{s['invented_args']}, ignored constraints {s['ignored_constr']}",
                             "cause": "see D3 error log (per request)"})
    df = pd.DataFrame(rows)
    save_table(df, "E4_failure_analysis", "Part E: failure analysis across components")
    return df


def run(world, settings, quick=False, partB=None, partC=None):
    header("PART E - Evaluation over seeded scenarios")
    n = 10 if quick else max(30, settings.n_scenarios)
    scenarios = generate_scenarios(world, n, tag="partE")
    e1, _ = e1_algorithms(scenarios)
    e2, _ = e2_ablation(scenarios)
    e3 = e3_twists(world, scenarios)
    e4 = e4_failures(partB or {}, partC or {}, os.path.join(RESULTS_DIR, "partD_summary.json"))
    save_json({"n_scenarios": n}, "partE_summary")
    return {"n_scenarios": n}
