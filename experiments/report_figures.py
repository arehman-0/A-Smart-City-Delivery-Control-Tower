"""Column-width comparison charts for the report, drawn from the result tables.

run_all.py calls this after Parts A-E.  Every chart is sized for one IEEE column
(~3.4 in when placed) with fonts that stay readable there, and carries the stamp with the
names and CMS IDs like every other figure (files: results/figures/R_*.png|pdf)."""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR
from src.outputs import header, save_fig

TAB = os.path.join(RESULTS_DIR, "tables")
WIN, DRAW, LOSS = "#31a354", "#bdbdbd", "#de2d26"
BLUE, LBLUE, ORANGE, GREY = "#3182bd", "#9ecae1", "#e6550d", "#969696"
RC = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
      "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.grid": True, "grid.alpha": 0.3,
      "axes.spines.top": False, "axes.spines.right": False}
W = 4.3          # figure width in inches (placed at ~3.4 in -> ~80% scale)


def table(name):
    p = os.path.join(TAB, f"{name}.csv")
    if not os.path.exists(p):
        return None
    skip = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                skip += 1
            else:
                break
    return pd.read_csv(p, skiprows=skip, keep_default_na=False)


def rate(s):
    """'64.0% [54.2, 72.7]' -> (64.0, 54.2, 72.7)"""
    m = re.match(r"\s*([\d.]+)%\s*\[([\d.]+),\s*([\d.]+)\]", str(s))
    return tuple(float(x) for x in m.groups()) if m else (np.nan, np.nan, np.nan)


def mci(s):
    """'3367 ± 1490' -> (3367.0, 1490.0)"""
    parts = str(s).replace(",", "").split("±")
    try:
        return float(parts[0]), (float(parts[1]) if len(parts) > 1 else 0.0)
    except ValueError:
        return np.nan, 0.0


def outcome_bars(ax, labels, rows):
    """Grouped win/draw/loss bars with Wilson error bars. rows: list of dicts with win/draw/loss."""
    x = np.arange(len(labels))
    for j, (col, colr) in enumerate([("win", WIN), ("draw", DRAW), ("loss", LOSS)]):
        r = [rate(row[col]) for row in rows]
        ax.bar(x + (j - 1) * 0.26, [v[0] for v in r], 0.26, color=colr, label=col,
               yerr=[[max(0, v[0] - v[1]) for v in r], [max(0, v[2] - v[0]) for v in r]],
               capsize=1.5, error_kw={"lw": 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% of games")
    ax.set_ylim(0, 100)
    ax.legend(ncol=3, loc="upper right", frameon=False)


def run():
    header("Column-width comparison charts for the report")
    with plt.rc_context(RC):
        _all()


def _all():
    # ---------------------------------------------------------------- A1 speed-up
    a1 = table("A1_vectorised_benchmark")
    if a1 is not None:
        fig, ax = plt.subplots(figsize=(W, 2.5))
        ax.plot(a1["cells"], a1["speed-up"], "o-", color=BLUE, label="cost map")
        ax.plot(a1["cells"], a1["legal speed-up"], "s-", color=ORANGE, label="legal-move masks")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("grid cells (instance tiled k x k)"); ax.set_ylabel("speed-up (loop / NumPy)")
        for x, y, g in zip(a1["cells"], a1["speed-up"], a1["grid"]):
            ax.annotate(g, (x, y), fontsize=6, xytext=(0, -10), textcoords="offset points", ha="center")
        ax.legend(frameon=False)
        save_fig(fig, "R_speedup")
    # ---------------------------------------------------------------- B3 admissibility
    b3 = table("B3_admissibility_consistency")
    if b3 is not None:
        lab = [h.replace("Manhattan x c_min (baseline 1)", "Manhattan (base 1)")
               .replace("Farthest stop LB (baseline 2)", "Farthest stop (base 2)")
               .replace("h_TDM - ", "h_TDM − ").replace("Sum of oracle distances (inadmissible)", "Sum of distances")
               .replace("exact oracle (LB maps)", "oracle").replace("depot/capacity term", "depot term")
               for h in b3["heuristic"]]
        col = [LOSS if a == "NO" else WIN for a in b3["admissible"]]
        fig, ax = plt.subplots(2, 1, figsize=(W, 4.4), sharex=False)
        y = np.arange(len(b3))
        ax[0].barh(y, b3["mean h/h*"].astype(float), color=col)
        ax[0].axvline(1, ls=":", color="k", lw=0.8)
        ax[0].set_yticks(y); ax[0].set_yticklabels(lab); ax[0].invert_yaxis()
        ax[0].set_xlabel("mean h / h*  (1 = perfect estimate)")
        ov = b3["overestimates"].astype(float)
        ax[1].barh(y, [max(v, 0.9) for v in ov], color=col)
        for yi, v in zip(y, ov):
            ax[1].text(max(v, 0.9) * 1.25, yi, "0 (admissible)" if v == 0 else f"{v:,.0f}", va="center", fontsize=6.3)
        ax[1].set_xscale("log"); ax[1].set_xlim(0.8, max(ov.max(), 10) * 40)
        ax[1].set_yticks(y); ax[1].set_yticklabels(lab); ax[1].invert_yaxis()
        ax[1].set_xlabel(f"states with h > h* (of {int(b3['states'].iloc[0]):,}; log scale)")
        save_fig(fig, "R_admissibility")
    # ---------------------------------------------------------------- B2b heuristics
    b2 = table("B2b_heuristics_scenarios")
    if b2 is not None:
        lab = ["UCS\n(h=0)", "Manhattan\n(base 1)", "Farthest\n(base 2)", "Tunnel-\naware M.", "h_TDM\n(ours)"][:len(b2)]
        v = [mci(x) for x in b2["nodes expanded"]]
        fig, ax = plt.subplots(figsize=(W, 2.6))
        ax.bar(range(len(b2)), [a for a, _ in v], yerr=[b for _, b in v], capsize=2,
               color=[GREY, "#fc9272", "#fdae6b", "#fdd0a2", WIN][:len(b2)])
        ax.set_yscale("log"); ax.set_ylabel("nodes expanded (log)")
        ax.set_xticks(range(len(b2))); ax.set_xticklabels(lab)
        for i, (a, _) in enumerate(v):
            ax.text(i, a * 1.15, f"{a:,.0f}", ha="center", fontsize=6.5)
        save_fig(fig, "R_heuristic_nodes")
    # ---------------------------------------------------------------- B4b inadmissible
    b4 = table("B4b_inadmissible_scenarios")
    if b4 is not None:
        lab = [v.replace("A* (h_TDM, w=1)", "A*").replace("WA* w=", "w=").replace("A* + h_sum (inadmissible)", "h_sum")
               .replace("Greedy (h_TDM)", "Greedy") for v in b4["variant"]]
        g = [mci(v) for v in b4["gap % (mean ± CI)"]]
        e = [mci(v) for v in b4["expanded (mean ± CI)"]]
        fig, ax = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
        ax[0].bar(range(len(b4)), [v[0] for v in g], yerr=[v[1] for v in g], capsize=2, color=ORANGE)
        ax[0].set_ylabel("optimality gap %")
        ax[1].bar(range(len(b4)), [v[0] for v in e], yerr=[v[1] for v in e], capsize=2, color=BLUE)
        ax[1].set_yscale("log"); ax[1].set_ylabel("nodes expanded (log)")
        ax[1].set_xticks(range(len(b4))); ax[1].set_xticklabels(lab)
        save_fig(fig, "R_inadmissible")
    # ---------------------------------------------------------------- B5 IDS vs A*
    b5 = table("B5_ids_vs_astar_memory")
    if b5 is not None:
        fig, ax = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
        ax[0].plot(b5["BFS depth"], b5["A* expanded"], "o-", color=BLUE, label="A* (tunnel-aware Manhattan)")
        ax[0].plot(b5["BFS depth"], b5["IDS expanded"], "s-", color=ORANGE, label="IDS (on-path check)")
        ax[0].set_yscale("log"); ax[0].set_ylabel("nodes expanded"); ax[0].legend(frameon=False)
        ax[1].plot(b5["BFS depth"], b5["A* peak stored"], "o-", color=BLUE, label="A* stored nodes")
        ax[1].plot(b5["BFS depth"], b5["IDS peak stored"], "s-", color=ORANGE, label="IDS stored nodes")
        for cap in (64, 128, 256):
            ax[1].axhline(cap, ls=":", color=GREY, lw=0.8)
            ax[1].text(b5["BFS depth"].min(), cap * 1.03, f"cap {cap}", fontsize=6, color=GREY)
        ax[1].set_xlabel("solution depth (moves)"); ax[1].set_ylabel("peak stored nodes")
        ax[1].legend(frameon=False)
        save_fig(fig, "R_ids_vs_astar")
    # ---------------------------------------------------------------- C1 pruning
    c1 = table("C1_minimax_vs_alphabeta")
    if c1 is not None:
        fig, ax = plt.subplots(figsize=(W, 2.6))
        d = c1["depth (plies)"]
        ax.plot(d, c1["Minimax nodes"], "o-", color=GREY, label="Minimax")
        ax.plot(d, c1["AB natural order"], "^-", color=LBLUE, label="Alpha-Beta, natural order")
        ax.plot(d, c1["AB our ordering"], "s-", color=BLUE, label="Alpha-Beta, our ordering")
        for x, y, s in zip(d, c1["AB our ordering"], c1["saved ours %"]):
            ax.annotate(f"-{s:.0f}%", (x, y), fontsize=6, xytext=(0, -10), textcoords="offset points", ha="center")
        ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes per decision")
        ax.legend(frameon=False)
        save_fig(fig, "R_pruning")
    # ---------------------------------------------------------------- C3 games
    c3 = table("C3_games_vs_chaser")
    if c3 is not None:
        lab = ["Planner\nonly", "Alpha-Beta\ndefault w", "Alpha-Beta\ntuned w", "Minimax\ntuned w"][:len(c3)]
        fig, ax = plt.subplots(figsize=(W, 2.6))
        outcome_bars(ax, lab, c3.to_dict("records"))
        save_fig(fig, "R_games")
    # ---------------------------------------------------------------- C5 + C6 ablations (one figure)
    c5, c6 = table("C5_eval_feature_ablation"), table("C6_stalemate_breaker")
    if c5 is not None and c6 is not None:
        fig, ax = plt.subplots(2, 1, figsize=(W, 4.3))
        outcome_bars(ax[0], [v.replace("without ", "−").replace("full (tuned)", "full") for v in c5["evaluation"]],
                     c5.to_dict("records"))
        ax[0].set_title("(a) evaluation features removed one at a time")
        outcome_bars(ax[1], [f"patience\n{v}" for v in c6["patience (turns)"]], c6.to_dict("records"))
        ax[1].set_title("(b) stalemate breaker: stalled turns before playing boldly")
        save_fig(fig, "R_game_ablation")
    # ---------------------------------------------------------------- C4 slip
    c4 = table("C4_slip_replanning")
    if c4 is not None:
        p = c4["slip p"].astype(float)
        fig, ax = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
        rp = [mci(v) for v in c4["replans / game"]]
        ax[0].errorbar(p, [a for a, _ in rp], yerr=[b for _, b in rp], fmt="o-", color=BLUE, capsize=2,
                       label="replans per game")
        ax0b = ax[0].twinx()
        ax0b.plot(p, c4["extra cost %"].astype(float), "s--", color=ORANGE, label="extra cost % (wins)")
        ax0b.spines["top"].set_visible(False); ax0b.grid(False)
        ax[0].set_ylabel("replans per game"); ax0b.set_ylabel("extra cost %", color=ORANGE)
        h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax0b.get_legend_handles_labels()
        ax[0].legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
        w = [rate(v) for v in c4["win"]]; lo = [rate(v) for v in c4["loss"]]
        ax[1].errorbar(p, [v[0] for v in w], yerr=[[v[0] - v[1] for v in w], [v[2] - v[0] for v in w]],
                       fmt="o-", color=WIN, capsize=2, label="win")
        ax[1].errorbar(p, [v[0] for v in lo], yerr=[[v[0] - v[1] for v in lo], [v[2] - v[0] for v in lo]],
                       fmt="s-", color=LOSS, capsize=2, label="loss")
        ax[1].set_xlabel("slip probability p"); ax[1].set_ylabel("% of games"); ax[1].legend(frameon=False)
        save_fig(fig, "R_slip")
    # ---------------------------------------------------------------- C7 expectiminimax
    c7 = table("C7_expectiminimax")
    if c7 is not None:
        fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
        outcome_bars(ax[0], ["Alpha-Beta", "Expecti-\nminimax"], c7.to_dict("records"))
        ax[0].legend(ncol=1, frameon=False, loc="upper right")
        ax[1].bar([0, 1], c7["nodes / engaged turn"].astype(float), color=[BLUE, LBLUE])
        ax[1].set_yscale("log"); ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Alpha-\nBeta", "Expecti-\nminimax"])
        ax[1].set_ylabel("nodes per decision")
        save_fig(fig, "R_expectimax")
    # ---------------------------------------------------------------- D2 LLM vs direct
    d2 = table("D2_summary")
    if d2 is not None:
        lab = [a.replace("LLM qwen3.5:", "").replace(" (validated)", "\nvalid.").replace(" (naive)", "\nnaive")
               .replace("Direct planner (ground-truth args)", "direct\nplanner") for a in d2["agent"]]
        cols = [BLUE, LBLUE, ORANGE, "#fdae6b", GREY][:len(d2)]
        r = [rate(v) for v in d2["success"]]
        fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
        ax[0].bar(range(len(d2)), [v[0] for v in r], color=cols,
                  yerr=[[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]], capsize=2)
        ax[0].set_ylim(0, 105); ax[0].set_ylabel("success % (95% CI)")
        ax[0].set_xticks(range(len(d2))); ax[0].set_xticklabels(lab, fontsize=6)
        ax[1].bar(range(len(d2)), d2["mean_tool_calls"].astype(float), color=cols)
        ax[1].set_ylabel("tool calls / request"); ax[1].set_xticks(range(len(d2))); ax[1].set_xticklabels(lab, fontsize=6)
        save_fig(fig, "R_llm")
    # ---------------------------------------------------------------- D4 fault injection
    d4 = table("D4_validation_fault_injection")
    if d4 is not None:
        tot = d4[d4["argument source"] == "TOTAL"].iloc[0]
        cats = [("SILENT WRONG PLAN", "silent wrong plan", LOSS), ("misleading 'no route'", "misleading 'no route'", "#fd8d3c"),
                ("raw exception", "raw exception", "#fdd0a2"), ("false rejection", "false rejection", "#756bb1"),
                ("rejected with reason", "rejected with reason", "#74c476"), ("executed correctly", "executed correctly", WIN)]
        fig, ax = plt.subplots(figsize=(W, 2.5))
        seen = set()
        for row, mode in enumerate(["naive", "validated"]):
            left = 0
            for key, lab, colr in cats:
                v = int(tot.get(f"{mode}: {key}", 0) or 0)
                if v:
                    ax.barh(row, v, left=left, color=colr, label=None if lab in seen else lab)
                    seen.add(lab)
                    ax.text(left + v / 2, row, str(v), ha="center", va="center", fontsize=6.5)
                    left += v
        ax.set_yticks([0, 1]); ax.set_yticklabels(["without\nvalidation", "with\nvalidation"]); ax.invert_yaxis()
        ax.set_xlabel(f"plan_route calls ({int(tot['cases'])}: LLM-generated + injected)")
        ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=6.3)
        ax.grid(False)
        save_fig(fig, "R_fault_injection")
    # ---------------------------------------------------------------- E1 algorithms
    e1 = table("E1_algorithms_scenarios")
    if e1 is not None:
        lab = [a.replace(" (h_TDM)", "").replace("WA* w=2", "WA*\nw=2") for a in e1["algorithm"]]
        rt = [mci(v) for v in e1["runtime ms"]]; gp = [mci(v) for v in e1["gap %"]]
        fig, ax = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True)
        ax[0].bar(range(len(e1)), [a for a, _ in rt], yerr=[b for _, b in rt], capsize=2, color=BLUE)
        ax[0].set_yscale("log"); ax[0].set_ylabel("runtime ms (log)")
        ax[1].bar(range(len(e1)), [a for a, _ in gp], yerr=[b for _, b in gp], capsize=2, color=ORANGE)
        ax[1].set_ylabel("gap to optimal %"); ax[1].set_xticks(range(len(e1))); ax[1].set_xticklabels(lab)
        save_fig(fig, "R_algorithms")
    # ---------------------------------------------------------------- E2 ablation
    e2 = table("E2_heuristic_ablation")
    if e2 is not None:
        lab = [h.replace("h_TDM (ours)", "full h_TDM").replace("h_TDM - ", "−").replace("Farthest stop LB (baseline 2)", "farthest\n(base 2)")
               .replace("exact oracle (LB maps)", "oracle").replace("depot/capacity term", "depot\nterm")
               .replace("tunnel awareness", "tunnel\naware").replace("MST term", "MST") for h in e2["heuristic"]]
        x = e2["x more nodes than full"].astype(float)
        colr = [WIN if float(o) >= 100 else LOSS for o in e2["optimal %"]]
        fig, ax = plt.subplots(figsize=(W, 2.6))
        ax.bar(range(len(e2)), x, color=colr)
        for i, (v, o) in enumerate(zip(x, e2["optimal %"])):
            ax.text(i, v * 1.1, f"{v:.1f}x\n{float(o):.0f}% opt", ha="center", fontsize=6)
        ax.set_yscale("log"); ax.set_ylim(0.5, max(x) * 6)
        ax.set_ylabel("nodes relative to full h_TDM"); ax.set_xticks(range(len(e2))); ax.set_xticklabels(lab)
        save_fig(fig, "R_ablation")
    # ---------------------------------------------------------------- E3 twists
    e3 = table("E3_twist_ablation")
    if e3 is not None:
        lab = ["none", "tunnels", "one-way", "capacity\n(ours)", "all three"][:len(e3)]
        c = [mci(v) for v in e3["optimal cost"]]; n = [mci(v) for v in e3["A* nodes"]]
        colr = [GREY, LBLUE, ORANGE, WIN, "#756bb1"][:len(e3)]
        fig, ax = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
        ax[0].bar(range(len(e3)), [a for a, _ in c], yerr=[b for _, b in c], capsize=2, color=colr)
        ax[0].set_ylabel("optimal tour cost")
        ax[1].bar(range(len(e3)), [a for a, _ in n], yerr=[b for _, b in n], capsize=2, color=colr)
        ax[1].set_ylabel("A* nodes expanded"); ax[1].set_xticks(range(len(e3))); ax[1].set_xticklabels(lab)
        save_fig(fig, "R_twists")


if __name__ == "__main__":
    run()
