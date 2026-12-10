"""Part C - The rival (chaser).

C1  Minimax vs Alpha-Beta node counts, depths 2..max, with / without our move ordering
C2  evaluation-weight tuning by grid search over game results (tuning seeds)
C3  >= 30 games per agent (fresh evaluation seeds): win / draw / loss with Wilson 95% CI
C4  slip analysis: replanning frequency, extra cost, what the deterministic assumption misses
C5  evaluation-feature ablation (drop one feature at a time)
"""
from __future__ import annotations

import itertools
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import experiment_seed
from src.game import AgentEval, EvalWeights, GameSearch, manhattan
from src.heuristics import HeuristicFactory
from src.outputs import header, log, save_fig, save_json, save_table
from src.problem import DeliveryProblem
from src.render import draw_world
from src.simulate import Simulator
from src.stats import fmt_ci, fmt_rate, mean_ci, wilson


def play(world, weights, policy, n, tag, record=False, ordering=True):
    base = experiment_seed(tag) % (2 ** 31)
    return [Simulator(world, weights=weights, policy=policy, seed=base + g, record=record,
                      ordering=ordering).run() for g in range(n)]


def wdl(res):
    n = len(res)
    w = sum(r.outcome == "win" for r in res)
    d = sum(r.outcome == "draw" for r in res)
    l = sum(r.outcome == "loss" for r in res)
    return w, d, l, n


# =========================================================================== C1
def sample_positions(world, k, seed):
    """Positions where the game search is actually used: rival within the engage radius."""
    rng = np.random.default_rng(seed)
    p = DeliveryProblem(world)
    hf = HeuristicFactory(p)
    free = [tuple(map(int, x)) for x in np.argwhere(world.free)]
    out = []
    while len(out) < k:
        a = free[int(rng.integers(len(free)))]
        cand = [c for c in free if 2 <= manhattan(a, c) <= world.settings.engage_radius]
        if not cand or a == world.depot:
            continue
        r = cand[int(rng.integers(len(cand)))]
        t = int(rng.integers(len(hf.nodes)))
        if not np.isfinite(hf.D[t][world.idx(a)]):
            continue
        out.append((a, r, world.cell(hf.nodes[t]), hf.D[t]))
    return out


def c1_nodes(world, weights, quick):
    positions = sample_positions(world, 20 if quick else 60, experiment_seed("C1") % 2**31)
    max_d = max(world.rival_depth, 5 if quick else 6)
    rows = []
    for depth in range(2, max_d + 1):
        mm, ab_ord, ab_nat, same = [], [], [], 0
        t_mm = t_ab = 0.0
        for a, r, tgt, dist in positions:
            ev = AgentEval(world, weights)
            ev.set_target(dist)
            g1 = GameSearch(world, ev, window=world.settings.game_window, ordering=True)
            g2 = GameSearch(world, ev, window=world.settings.game_window, ordering=False)
            t0 = time.perf_counter()
            act_m, v_m, n_m = g1.decide_agent(a, r, tgt, depth, "minimax")
            t_mm += time.perf_counter() - t0
            t0 = time.perf_counter()
            act_a, v_a, n_a = g1.decide_agent(a, r, tgt, depth, "alphabeta")
            t_ab += time.perf_counter() - t0
            _, v_n, n_n = g2.decide_agent(a, r, tgt, depth, "alphabeta")
            same += abs(v_m - v_a) < 1e-6 and abs(v_m - v_n) < 1e-6
            mm.append(n_m); ab_ord.append(n_a); ab_nat.append(n_n)
        rows.append({"depth (plies)": depth, "rival limit": "<- rival depth" if depth == world.rival_depth else "",
                     "Minimax nodes": round(np.mean(mm), 1),
                     "AB natural order": round(np.mean(ab_nat), 1),
                     "AB our ordering": round(np.mean(ab_ord), 1),
                     "saved natural %": round(100 * (1 - np.mean(ab_nat) / np.mean(mm)), 1),
                     "saved ours %": round(100 * (1 - np.mean(ab_ord) / np.mean(mm)), 1),
                     "same root value": f"{same}/{len(positions)}",
                     "Minimax ms": round(1e3 * t_mm / len(positions), 2),
                     "AB ms": round(1e3 * t_ab / len(positions), 2)})
    df = pd.DataFrame(rows)
    save_table(df, "C1_minimax_vs_alphabeta",
               f"Part C: mean nodes per decision over {len(positions)} engaged positions "
               f"({world.settings.game_window}x{world.settings.game_window} window)")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(df["depth (plies)"], df["Minimax nodes"], "o-", label="Minimax")
    ax.plot(df["depth (plies)"], df["AB natural order"], "^-", label="Alpha-Beta (natural order)")
    ax.plot(df["depth (plies)"], df["AB our ordering"], "s-", label="Alpha-Beta (our ordering)")
    ax.axvline(world.rival_depth, ls=":", color="grey")
    ax.text(world.rival_depth + 0.05, df["AB our ordering"].min(), "rival depth", fontsize=7)
    ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes per decision")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    save_fig(fig, "C_nodes_by_depth", "Pruning savings by depth")
    return df


# =========================================================================== C2
def c2_tune(world, quick):
    grid = {"safety": [0.5, 1.0, 2.0, 4.0], "mobility": [0.0, 0.5, 1.5], "tunnel": [0.0, 0.5, 1.5]}
    if quick:
        grid = {"safety": [1.0, 4.0], "mobility": [0.0, 1.5], "tunnel": [0.0, 1.5]}
    n = 12 if quick else 30
    rows = []
    for s, m, t in itertools.product(grid["safety"], grid["mobility"], grid["tunnel"]):
        wts = EvalWeights(progress=1.0, safety=s, mobility=m, tunnel=t, terrain=0.3)
        res = play(world, wts, "alphabeta", n, "C2-tuning")
        w, d, l, _ = wdl(res)
        rows.append({"safety": s, "mobility": m, "tunnel": t, "wins": w, "draws": d, "losses": l,
                     "score": w + 0.5 * d,
                     "mean cost (wins)": round(np.mean([r.cost for r in res if r.outcome == "win"]), 1)
                     if w else float("nan")})
    df = pd.DataFrame(rows).sort_values(["score", "wins", "mean cost (wins)"], ascending=[False, False, True])
    save_table(df.head(12), "C2_weight_tuning",
               f"Part C: grid search over evaluation weights ({len(rows)} configs x {n} tuning games; top 12)")
    best = df.iloc[0]
    bw = EvalWeights(progress=1.0, safety=float(best["safety"]), mobility=float(best["mobility"]),
                     tunnel=float(best["tunnel"]), terrain=0.3)
    # heatmap safety x tunnel (max over mobility)
    piv = pd.DataFrame(rows).groupby(["safety", "tunnel"])["score"].max().unstack()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    im = ax.imshow(piv.values, cmap="viridis", origin="lower")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    ax.set_xlabel("w_tunnel"); ax.set_ylabel("w_safety")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax, label=f"wins + draws/2 (of {n})")
    save_fig(fig, "C_tuning_heatmap", "Weight tuning (best over w_mobility)")
    return df, bw


# =========================================================================== C3
def c3_games(world, tuned, quick):
    n = 30 if quick else world.settings.n_games
    agents = [("Planner only (ignores rival)", "planner", EvalWeights()),
              ("Alpha-Beta, default weights", "alphabeta", EvalWeights()),
              ("Alpha-Beta, tuned weights (ours)", "alphabeta", tuned)]
    rows, allres = [], {}
    for name, pol, wts in agents:
        t0 = time.perf_counter()
        res = play(world, wts, pol, n, "C3-eval")
        w, d, l, _ = wdl(res)
        allres[name] = res
        rows.append({"agent": name, "games": n, "win": fmt_rate(w, n), "draw": fmt_rate(d, n),
                     "loss": fmt_rate(l, n),
                     "cost of wins": fmt_ci([r.cost for r in res if r.outcome == "win"], 1),
                     "parcels delivered": fmt_ci([r.delivered for r in res], 2),
                     "game nodes / game": round(np.mean([r.game_nodes for r in res]), 0),
                     "s / game": round((time.perf_counter() - t0) / n, 3)})
    # minimax with tuned weights: same decisions, more nodes (sanity + cost)
    nm = 10 if quick else 30
    res_m = play(world, tuned, "minimax", nm, "C3-eval")
    res_a = allres["Alpha-Beta, tuned weights (ours)"][:nm]
    same = sum(a.outcome == b.outcome and abs(a.cost - b.cost) < 1e-9 for a, b in zip(res_m, res_a))
    w, d, l, _ = wdl(res_m)
    rows.append({"agent": "Minimax, tuned weights", "games": nm, "win": fmt_rate(w, nm), "draw": fmt_rate(d, nm),
                 "loss": fmt_rate(l, nm), "cost of wins": fmt_ci([r.cost for r in res_m if r.outcome == "win"], 1),
                 "parcels delivered": fmt_ci([r.delivered for r in res_m], 2),
                 "game nodes / game": round(np.mean([r.game_nodes for r in res_m]), 0),
                 "s / game": float("nan")})
    df = pd.DataFrame(rows)
    save_table(df, "C3_games_vs_chaser",
               f"Part C: games against the chaser (rival depth {world.rival_depth}), Wilson 95% CI")
    log(f"Minimax and Alpha-Beta produced identical games in {same}/{nm} seeds (same decisions)")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = list(allres)
    for j, outcome in enumerate(["win", "draw", "loss"]):
        ps = [wilson(sum(r.outcome == outcome for r in allres[a]), len(allres[a])) for a in names]
        ax.bar(np.arange(len(names)) + (j - 1) * 0.27, [100 * p[0] for p in ps], 0.27,
               yerr=[[max(0.0, 100 * (p[0] - p[1])) for p in ps], [max(0.0, 100 * (p[2] - p[0])) for p in ps]],
               capsize=3, label=outcome, color=["#31a354", "#bdbdbd", "#de2d26"][j])
    ax.set_xticks(range(len(names))); ax.set_xticklabels([x.replace(", ", "\n") for x in names], fontsize=7)
    ax.set_ylabel("% of games"); ax.legend(fontsize=8); ax.set_ylim(0, 100)
    save_fig(fig, "C_win_draw_loss", f"{n} games per agent vs chaser (95% Wilson CI)")
    return df, allres, same


# =========================================================================== C4
def c4_slip(world, tuned, quick):
    slips = sorted({0.0, 0.1, round(world.slip, 2), 0.3, 0.5})
    n = 20 if quick else 60
    rows = []
    for p in slips:
        w2 = copy.copy(world)
        w2.slip = p
        res = play(w2, tuned, "alphabeta", n, "C4-slip")
        w, d, l, _ = wdl(res)
        steps = sum(r.steps for r in res)
        wins = [r for r in res if r.outcome == "win"]
        losses = [r for r in res if r.outcome == "loss"]
        eng_slips = sum(r.engaged_slips for r in res)
        rows.append({"slip p": p, "win": fmt_rate(w, n), "loss": fmt_rate(l, n),
                     "replans / game": fmt_ci([r.replans_after_slip for r in res], 1),
                     "replan rate / step": round(sum(r.replans_after_slip for r in res) / max(steps, 1), 3),
                     "extra cost (wins)": fmt_ci([r.cost - r.planned_cost for r in wins], 1),
                     "extra cost %": round(100 * np.mean([(r.cost - r.planned_cost) / r.planned_cost for r in wins]), 1) if wins else float("nan"),
                     "slips while engaged": eng_slips,
                     "eval drop / engaged slip": round(sum(r.eval_drop_on_slip for r in res) / eng_slips, 2) if eng_slips else 0.0,
                     "slip next to rival": sum(r.danger_slips for r in res),
                     "losses right after slip": f"{sum(r.capture_after_slip for r in losses)}/{len(losses)}",
                     "replan ms / game": round(1e3 * np.mean([r.replan_time_s for r in res]), 1)})
    df = pd.DataFrame(rows)
    save_table(df, "C4_slip_replanning",
               f"Part C: slip in the simulator vs deterministic game search ({n} games per p)")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].plot(df["slip p"], [float(x.split(" ")[0]) for x in df["replans / game"]], "o-")
    ax[0].set_xlabel("slip probability"); ax[0].set_ylabel("replans per game"); ax[0].grid(alpha=.3)
    wr = [float(x.split("%")[0]) for x in df["win"]]
    lr = [float(x.split("%")[0]) for x in df["loss"]]
    ax[1].plot(df["slip p"], wr, "o-", color="#31a354", label="win %")
    ax[1].plot(df["slip p"], lr, "s-", color="#de2d26", label="loss %")
    ax[1].set_xlabel("slip probability"); ax[1].set_ylabel("% of games"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    save_fig(fig, "C_slip_effect", "Effect of slip probability")
    return df


# =========================================================================== C5
def c5_feature_ablation(world, tuned, quick):
    n = 20 if quick else 60
    rows = []
    base = tuned.__dict__.copy()
    for feat in ["none", "safety", "mobility", "tunnel", "terrain", "progress"]:
        d = dict(base)
        if feat != "none":
            d[feat] = 0.0
        res = play(world, EvalWeights(**d), "alphabeta", n, "C5-ablation")
        w, dr, l, _ = wdl(res)
        rows.append({"evaluation": "full (tuned)" if feat == "none" else f"without {feat}",
                     "win": fmt_rate(w, n), "draw": fmt_rate(dr, n), "loss": fmt_rate(l, n),
                     "parcels": fmt_ci([r.delivered for r in res], 2)})
    df = pd.DataFrame(rows)
    save_table(df, "C5_eval_feature_ablation", f"Part C: evaluation-function feature ablation ({n} games each)")
    return df


# =========================================================================== C6
def c6_patience(world, tuned, quick):
    """Stalemate breaker: without it the van and the chaser can dead-lock near a guarded stop."""
    n = 20 if quick else 60
    rows = []
    for pat in [0, 8, 12, 20]:
        w2 = copy.copy(world)
        w2.settings = copy.copy(world.settings)
        w2.settings.patience = pat
        res = play(w2, tuned, "alphabeta", n, "C6-patience")
        w, d, l, _ = wdl(res)
        rows.append({"patience (turns)": "off" if pat == 0 else pat, "win": fmt_rate(w, n),
                     "draw": fmt_rate(d, n), "loss": fmt_rate(l, n),
                     "bold turns / game": round(np.mean([r.bold_turns for r in res]), 1),
                     "parcels": fmt_ci([r.delivered for r in res], 2)})
    df = pd.DataFrame(rows)
    save_table(df, "C6_stalemate_breaker",
               f"Part C: stalemate breaker (progress weight x{world.settings.boldness} after N stalled turns), {n} games each")
    return df


# =========================================================================== C7
def c7_expectimax(world, tuned, quick):
    """Does modelling the slip inside the game tree (expectiminimax) fix the deterministic gap?"""
    n = 20 if quick else 60
    rows = []
    for name, pol in [("Alpha-Beta (deterministic model)", "alphabeta"),
                      ("Expectiminimax (slip-aware, ours)", "expectimax")]:
        t0 = time.perf_counter()
        res = play(world, tuned, pol, n, "C7-chance")
        w, d, l, _ = wdl(res)
        losses = [r for r in res if r.outcome == "loss"]
        eng = sum(r.engaged_turns for r in res)
        rows.append({"agent": name, "games": n, "win": fmt_rate(w, n), "draw": fmt_rate(d, n),
                     "loss": fmt_rate(l, n), "nodes / engaged turn": round(sum(r.game_nodes for r in res) / max(eng, 1), 0),
                     "slip next to rival": sum(r.danger_slips for r in res),
                     "losses right after slip": f"{sum(r.capture_after_slip for r in losses)}/{len(losses)}",
                     "s / game": round((time.perf_counter() - t0) / n, 3)})
    df = pd.DataFrame(rows)
    save_table(df, "C7_expectiminimax", f"Part C: deterministic Alpha-Beta vs slip-aware expectiminimax ({n} games each)")
    return df


def c_episode_figure(world, tuned):
    for g in range(40):
        sim = Simulator(world, weights=tuned, policy="alphabeta", seed=experiment_seed("C-fig") % 2**31 + g,
                        record=True)
        res = sim.run()
        if res.outcome == "win" and res.engaged_turns > 5:
            break
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    trail = [world.depot] + [t["agent"] for t in res.trace]
    rtrail = [t["rival"] for t in res.trace]
    draw_world(world, ax, trail=trail, rival_trail=rtrail, rival=rtrail[-1], agent=trail[-1], show_stamp=False,
               title=f"Episode vs chaser: {res.outcome}, cost {res.cost:g}, {res.slips} slips, "
                     f"{res.engaged_turns} Alpha-Beta turns, {res.teleports} teleports")
    save_fig(fig, "C_episode")


def run(world, settings, quick=False):
    header("PART C - The rival agent (chaser)")
    default = EvalWeights()
    c1 = c1_nodes(world, default, quick)
    c2, tuned = c2_tune(world, quick)
    log(f"Tuned weights: {tuned}")
    c3, allres, same = c3_games(world, tuned, quick)
    c4 = c4_slip(world, tuned, quick)
    c5 = c5_feature_ablation(world, tuned, quick)
    c6 = c6_patience(world, tuned, quick)
    c7 = c7_expectimax(world, tuned, quick)
    c_episode_figure(world, tuned)
    ours = allres["Alpha-Beta, tuned weights (ours)"]
    losses = [r for r in ours if r.outcome == "loss"]
    summary = {"tuned_weights": tuned.__dict__, "minimax_equals_alphabeta_games": same,
               "c3": c3.to_dict("records"), "c1": c1.to_dict("records"),
               "loss_after_slip": sum(r.capture_after_slip for r in losses), "losses": len(losses),
               "loss_while_engaged": sum(r.engaged_turns > 0 for r in losses)}
    save_json(summary, "partC_summary")
    return summary, tuned
