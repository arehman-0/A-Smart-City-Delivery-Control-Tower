"""Task 1 experiments - rival agent (Minimax / Alpha-Beta on the 7 x 7 game).

T1a  nodes searched by Minimax and Alpha-Beta (with / without our move ordering), depth 1..6
T1b  weight tuning of our evaluation function (grid search, common random numbers)
T1c  >= 30 games per agent (we play 100): wins / draws / losses with Wilson 95 % CIs
T1d  replanning: how often slips and evasions force a new plan (+ slip-probability sweep)
T1e  feature ablation (each evaluation feature switched off)
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.stats import fmt_ci, fmt_rate, mean_ci, wilson
from tower.outputs import header, log, save_fig, save_json, save_table
from tower.rival import FEATURES, TripGame, Weights, manhattan, node_counts
from tower.system import save_weights

_W = {}


def _init(settings):
    from tower.core import build_city
    from tower.csp import FleetCSP
    from tower.parcels import daily_parcels
    from tower.pconfig import resolve
    P = resolve(settings)
    city = build_city(P)
    trips = []
    for d in range(10):
        ps = daily_parcels(P, city, d)
        csp = FleetCSP(P, city, ps)
        r = csp.backtracking(max_assignments=20000, time_limit=20)
        groups = {}
        for pid, val in r.assignment.items():
            groups.setdefault(val, []).append(csp.by_id[pid].cell)
        trips += [g for g in groups.values() if len(g) >= 2]
    _W["city"], _W["trips"], _W["P"] = city, trips, P


def _play(job):
    if "city" not in _W:
        _init(job["settings"])
    city, trips, P = _W["city"], _W["trips"], _W["P"]
    s = P.settings
    g = job["game"]
    tg = TripGame(city, trips[g % len(trips)], weights=Weights(**job.get("weights", {})),
                  policy=job["policy"], depth=job.get("depth", s.agent_depth), seed=1000 + g,
                  slip=job.get("slip"), window=s.game_window, engage=s.engage_radius,
                  sense=s.rival_sense_radius, ordering=job.get("ordering", True))
    r = tg.run()
    return {"key": job["key"], "game": g, "outcome": r.outcome, "reason": r.reason, "cost": r.cost,
            "steps": r.steps, "delivered": r.delivered, "targets": r.n_targets, "slips": r.slips,
            "replans": r.replans, "replans_slip": r.replans_after_slip,
            "replans_evasion": r.replans_after_evasion, "engaged": r.engaged_turns,
            "nodes": r.game_nodes, "planned": tg.planned_cost}


def play_many(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_play, jobs, chunksize=2))


def wdl_row(label, rows):
    n = len(rows)
    k = {o: sum(r["outcome"] == o for r in rows) for o in ("win", "draw", "loss")}
    return {"agent": label, "games": n, "win": fmt_rate(k["win"], n), "draw": fmt_rate(k["draw"], n),
            "loss": fmt_rate(k["loss"], n),
            "parcels delivered": fmt_ci([r["delivered"] / max(1, r["targets"]) * 100 for r in rows]) + " %",
            "replans / game": fmt_ci([r["replans"] for r in rows]),
            "game nodes / game": f"{np.mean([r['nodes'] for r in rows]):.0f}"}


def collect_positions(settings, k=40):
    """Positions where the van is engaged (chaser within the engage radius) from real games."""
    _init(settings)
    city, trips = _W["city"], _W["trips"]
    pos = []
    g = 0
    while len(pos) < k and g < 400:
        tg = TripGame(city, trips[g % len(trips)], policy="alphabeta", seed=5000 + g, record=True)
        r = tg.run()
        eng = [t for t in r.trace if t["engaged"] and t["van"] != t["chaser"]]
        if eng:
            t = eng[len(eng) // 2]
            remaining = [c for c in trips[g % len(trips)]]
            pos.append((t["van"], t["chaser"], t["battery"], remaining[t["delivered"]:] + [city.depot]))
        g += 1
    return city, pos


def run(tower, quick=False, workers=None):
    header("TASK 1 - Rival agent: Minimax / Alpha-Beta on a 7x7 game, 100 games, replanning")
    P = tower.project
    s = P.settings
    settings = tower.settings
    workers = workers or max(2, (os.cpu_count() or 4) - 2)
    n_games = 40 if quick else s.n_games
    tune_games = 12 if quick else 30

    # ------------------------------------------------------------- T1a node counts
    city, positions = collect_positions(settings, k=12 if quick else 40)
    depths = list(range(1, 5 if quick else 7))
    rows = node_counts(city, positions, depths, weights=tower.weights, window=s.game_window)
    df = pd.DataFrame(rows)
    save_table(df, "T1a_nodes_by_depth",
               f"Task 1: nodes searched per decision (mean over {len(positions)} engaged positions, "
               f"7x7 game, chaser depth {city.world.rival_depth})", floatfmt=1)
    _fig_nodes(df)

    # ------------------------------------------------------------- T1b weight tuning
    grid = {"safety": [1.0, 2.0, 4.0], "danger": [0.0, 6.0, 12.0], "progress": [0.5, 1.0, 2.0]}
    if quick:
        grid = {"safety": [2.0, 4.0], "danger": [0.0, 6.0], "progress": [1.0]}
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    jobs = [{"key": i, "game": g, "policy": "alphabeta", "weights": {**c}, "settings": settings}
            for i, c in enumerate(combos) for g in range(tune_games)]
    log(f"tuning: {len(combos)} weight vectors x {tune_games} games = {len(jobs)} games")
    out = play_many(jobs, workers)
    trows = []
    for i, c in enumerate(combos):
        rs = [o for o in out if o["key"] == i]
        w = sum(o["outcome"] == "win" for o in rs)
        d = sum(o["outcome"] == "draw" for o in rs)
        l_ = sum(o["outcome"] == "loss" for o in rs)
        trows.append({**c, "wins": w, "draws": d, "losses": l_, "score": w + 0.5 * d,
                      "mean cost (wins)": float(np.mean([o["cost"] for o in rs if o["outcome"] == "win"]
                                                         or [np.nan]))})
    tdf = pd.DataFrame(trows).sort_values(["score", "mean cost (wins)"], ascending=[False, True])
    save_table(tdf.head(12), "T1b_weight_tuning",
               f"Task 1: grid search over evaluation weights ({len(combos)} vectors x {tune_games} "
               "tuning games, same games for every vector; top 12)", floatfmt=2)
    best = tdf.iloc[0]
    tuned = Weights(**{**Weights().__dict__, **{k: float(best[k]) for k in grid}})
    save_weights(tuned, {"grid": grid, "tuning_games": tune_games})
    tower.weights = tuned
    _fig_tuning(tdf, grid)

    # ------------------------------------------------------------- T1c games
    agents = [("Planner only (ignores the rival)", "planner", {}, None),
              ("Alpha-Beta, default weights", "alphabeta", Weights().__dict__, None),
              ("Alpha-Beta, tuned weights (ours)", "alphabeta", tuned.__dict__, None),
              ("Minimax, tuned weights", "minimax", tuned.__dict__, None)]
    jobs = []
    for i, (_lab, pol, w, _) in enumerate(agents):
        ng = n_games if pol != "minimax" else max(30, n_games // 2)
        # evaluation games use different seeds from the tuning games
        jobs += [{"key": i, "game": 10_000 + g, "policy": pol, "weights": w, "settings": settings}
                 for g in range(ng)]
    out = play_many(jobs, workers)
    grows = []
    per = {}
    for i, (lab, pol, _w, _) in enumerate(agents):
        rs = [o for o in out if o["key"] == i]
        per[lab] = rs
        grows.append(wdl_row(lab, rs))
    gdf = pd.DataFrame(grows)
    save_table(gdf, "T1c_games",
               "Task 1: games against the chaser (depth 3, slip 0.16): win = trip delivered and back "
               "at the depot, loss = intercepted or battery empty, draw = step limit; Wilson 95% CI")
    _fig_wdl(per)

    # ------------------------------------------------------------- T1d replanning + slip sweep
    rs = per["Alpha-Beta, tuned weights (ours)"]
    steps = sum(r["steps"] for r in rs)
    rep = pd.DataFrame([{
        "games": len(rs), "moves": steps, "slips": sum(r["slips"] for r in rs),
        "replans": sum(r["replans"] for r in rs),
        "after a slip": sum(r["replans_slip"] for r in rs),
        "after an evasion": sum(r["replans_evasion"] for r in rs),
        "replans / game": fmt_ci([r["replans"] for r in rs]),
        "replans / 100 moves": f"{100 * sum(r['replans'] for r in rs) / max(1, steps):.1f}",
        "games with >= 1 replan": fmt_rate(sum(r["replans"] > 0 for r in rs), len(rs))}])
    save_table(rep, "T1d_replanning", "Task 1: how often the van had to replan (Alpha-Beta, tuned)")
    slips = [0.0, 0.08, 0.16, 0.30] if not quick else [0.0, 0.16, 0.30]
    jobs = [{"key": i, "game": 20_000 + g, "policy": "alphabeta", "weights": tuned.__dict__,
             "slip": p, "settings": settings} for i, p in enumerate(slips)
            for g in range(30 if quick else 60)]
    out = play_many(jobs, workers)
    srows = []
    for i, p in enumerate(slips):
        rs = [o for o in out if o["key"] == i]
        k = sum(o["outcome"] == "win" for o in rs)
        srows.append({"slip p": p, "games": len(rs), "win": fmt_rate(k, len(rs)),
                      "loss": fmt_rate(sum(o["outcome"] == "loss" for o in rs), len(rs)),
                      "replans / game": fmt_ci([o["replans"] for o in rs]),
                      "slip replans / game": fmt_ci([o["replans_slip"] for o in rs]),
                      "cost / planned": fmt_ci([o["cost"] / max(1, o["planned"]) for o in rs], 2),
                      "_win": k / len(rs), "_rep": np.mean([o["replans"] for o in rs])})
    sdf = pd.DataFrame(srows)
    save_table(sdf.drop(columns=["_win", "_rep"]), "T1d_slip_sweep",
               "Task 1: effect of the slip probability (instance value 0.16) on outcomes and replanning")
    _fig_slip(sdf)

    # ------------------------------------------------------------- T1e feature ablation
    if not quick:
        feats = FEATURES
        jobs = [{"key": f, "game": 30_000 + g, "policy": "alphabeta",
                 "weights": {**tuned.__dict__, f: 0.0}, "settings": settings}
                for f in ["(none)"] + feats for g in range(60)]
        for j in jobs:
            if j["key"] == "(none)":
                j["weights"] = tuned.__dict__
        out = play_many(jobs, workers)
        arows = []
        for f in ["(none)"] + feats:
            rs = [o for o in out if o["key"] == f]
            arows.append({"feature removed": f, "weight": "-" if f == "(none)" else getattr(tuned, f),
                          "win": fmt_rate(sum(o["outcome"] == "win" for o in rs), len(rs)),
                          "loss": fmt_rate(sum(o["outcome"] == "loss" for o in rs), len(rs))})
        save_table(pd.DataFrame(arows), "T1e_feature_ablation",
                   "Task 1: evaluation-feature ablation (weight set to 0), 60 games each")
    save_json({"tuned_weights": tuned.__dict__, "games": grows, "nodes": rows}, "t1_summary")
    return {"tuned": tuned, "games": gdf}


# ----------------------------------------------------------------------------- figures
def _fig_nodes(df):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.semilogy(df["depth"], df["minimax_nodes"], "o-", label="Minimax")
    ax.semilogy(df["depth"], df["ab_noorder_nodes"], "s--", label="Alpha-Beta (no ordering)")
    ax.semilogy(df["depth"], df["ab_ordered_nodes"], "^-", label="Alpha-Beta + our ordering")
    ax.set_xlabel("search depth (plies)")
    ax.set_ylabel("nodes per decision (log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save_fig(fig, "T1a_nodes_by_depth", "Task 1: nodes searched by depth")


def _fig_tuning(tdf, grid):
    import matplotlib.pyplot as plt
    keys = list(grid)
    piv = tdf.groupby([keys[0], keys[1]])["score"].max().unstack()
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    im = ax.imshow(piv.values, cmap="viridis", origin="lower")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{c:g}" for c in piv.index])
    ax.set_xlabel(f"weight '{keys[1]}'")
    ax.set_ylabel(f"weight '{keys[0]}'")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax, label="best score (wins + draws/2)")
    save_fig(fig, "T1b_tuning_heatmap", "Task 1: weight tuning")


def _fig_wdl(per):
    import matplotlib.pyplot as plt
    labs = list(per)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(labs))
    for j, (o, col) in enumerate([("win", "#1b9e77"), ("draw", "#999999"), ("loss", "#d95f02")]):
        ps, lo, hi = [], [], []
        for lab in labs:
            rs = per[lab]
            p, a, b = wilson(sum(r["outcome"] == o for r in rs), len(rs))
            ps.append(100 * p); lo.append(max(0.0, 100 * (p - a))); hi.append(max(0.0, 100 * (b - p)))
        ax.bar(x + (j - 1) * 0.27, ps, 0.27, yerr=[lo, hi], capsize=3, color=col, label=o)
    ax.set_xticks(x, [lab.replace(" (", "\n(").replace(", ", ",\n") for lab in labs], fontsize=7)
    ax.set_ylabel("% of games (Wilson 95% CI)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "T1c_win_draw_loss", "Task 1: games against the chaser")


def _fig_slip(sdf):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(sdf["slip p"], 100 * sdf["_win"], "o-", color="#1b9e77", label="win %")
    ax.set_xlabel("slip probability")
    ax.set_ylabel("win %")
    ax2 = ax.twinx()
    ax2.plot(sdf["slip p"], sdf["_rep"], "s--", color="#7570b3", label="replans / game")
    ax2.set_ylabel("replans / game")
    ax.axvline(0.16, color="grey", ls=":")
    ax.grid(alpha=0.3)
    fig.legend(fontsize=8, loc="upper center", ncol=2)
    save_fig(fig, "T1d_slip_sweep", "Task 1: slip vs outcome and replanning")
