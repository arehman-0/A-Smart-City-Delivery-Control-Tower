"""Overview figures for the report: the city with corridors, and the control-tower architecture."""
from __future__ import annotations

import numpy as np

from tower.outputs import save_fig
from tower.risk import CORRIDORS, corridor_grid


def run(tower):
    instance_table(tower)
    city_map(tower)
    architecture()


def instance_table(tower):
    """The project instance (from the CMS IDs) and our own model parameters."""
    import pandas as pd
    from tower.outputs import save_table
    P, s, w = tower.project, tower.project.settings, tower.city.world
    rows = [("instance id", P.inst["instance_id"], "new_instance.py --project + 3 CMS IDs"),
            ("city", f"{w.n}x{w.n}, depot {w.depot}, 6 stops", "OEL instance"),
            ("rival / slip", f"{w.adversary}, depth {w.rival_depth} / {w.slip}", "OEL instance"),
            ("fleet / capacity", f"{P.fleet_size} vans / {P.capacity} parcels", "instance"),
            ("capabilities", "; ".join(f"V{i}: {'+'.join(c)}" for i, c in enumerate(P.capabilities)), "instance"),
            ("parcels / stress test", f"{P.parcels_per_day} / {P.stress_parcels}", "instance"),
            ("slots / window width", f"{P.horizon} / {P.window_width}", "instance"),
            ("charging bays", str(P.bays), "instance"),
            ("extra risk causes", ", ".join(P.bn_extra), "instance"),
            ("risk lambda", str(P.risk_lambda), "instance"),
            ("disruptions", "; ".join(f"slot {e['slot']} {e['type']} ({e['target']})" for e in P.disruptions),
             "instance"),
            ("slot length / trip margin", f"{s.slot_length:.0f} cost units / {s.trip_slack:.2f}", "ours"),
            ("battery", f"{s.battery_capacity:.0f} units = {int(s.battery_capacity // s.slot_length)} slots", "ours"),
            ("special-class share", f"{100 * s.special_share:.0f} %", "ours"),
            ("game window / van depth", f"{s.game_window}x{s.game_window} / {s.agent_depth} plies", "ours"),
            ("engage / sense radius", f"{s.engage_radius} / {s.rival_sense_radius}", "ours"),
            ("interception penalty", f"{s.intercept_penalty:.0f} time units", "ours")]
    save_table(pd.DataFrame(rows, columns=["item", "value", "source"]), "P_instance",
               "Project instance and model parameters")


def city_map(tower):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from src.render import draw_world
    city = tower.city
    fig, ax = plt.subplots(figsize=(7.0, 7.2))
    draw_world(city.world, ax=ax, show_stamp=False)
    zone = corridor_grid(city.n)
    cols = {"north": "#1f77b4", "south": "#2ca02c", "east": "#d62728", "west": "#9467bd",
            "centre": "#ff7f0e"}
    for z in CORRIDORS:
        mask = (zone == z)
        rr, cc = np.nonzero(mask)
        ax.scatter(cc, rr, s=3, c=cols[z], alpha=0.35, marker="s", zorder=3)
    for k, (a, b) in enumerate(city.tunnels):
        ax.annotate(f"T{k + 1}", (a[1], a[0]), fontsize=8, weight="bold", color="#b30000", zorder=9)
        ax.annotate(f"T{k + 1}", (b[1], b[0]), fontsize=8, weight="bold", color="#b30000", zorder=9)
    ax.legend(handles=[Patch(color=cols[z], label=f"{z} corridor", alpha=0.6) for z in CORRIDORS],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=7, frameon=False)
    P = tower.project
    save_fig(fig, "P0_city_map", f"Instance {P.inst['instance_id']}: depot, stops 1-6, tunnels, "
                                 "one-way streets, corridors")


def architecture():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    boxes = {
        "user": (0.2, 3.9, 2.0, 0.8, "User (plain language)", "#fff7bc"),
        "llm": (0.2, 2.5, 2.0, 1.0, "LLM dispatcher\n(Ollama, ReAct)\n+ validation layer", "#fee391"),
        "csp": (3.0, 3.7, 2.2, 1.0, "Task 2: fleet CSP\nbacktracking MRV+FC+LCV\nmin-conflicts", "#c6dbef"),
        "bn": (3.0, 2.2, 2.2, 1.0, "Task 3: Bayesian network\npgmpy exact + our\nrejection sampling", "#fcbba1"),
        "core": (6.0, 3.0, 2.0, 1.2, "OEL core\nplan(start, goals)\ncost(a, b)\nA* + h_TDM", "#c7e9c0"),
        "game": (6.0, 1.2, 2.0, 1.1, "Task 1: rival game\nMinimax / Alpha-Beta\n7x7 window", "#dadaeb"),
        "sim": (3.0, 0.4, 2.2, 1.1, "Task 4: daily loop\nslips, chasers,\ndisruptions -> reschedule", "#d9d9d9"),
        "dash": (8.4, 2.3, 1.5, 1.4, "Streamlit\ndashboard", "#f0f0f0"),
    }
    for k, (x, y, w, h, t, c) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)

    def arrow(a, b, txt=""):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.1))
        if txt:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, txt, fontsize=6.5, ha="center",
                    color="#555")
    arrow((1.2, 3.9), (1.2, 3.5), "request")
    arrow((2.2, 3.5), (3.0, 4.1), "reschedule")
    arrow((2.2, 3.0), (3.0, 2.7), "query_risk")
    arrow((2.2, 3.42), (6.0, 3.45), "")
    ax.text(2.75, 3.47, "plan_route", fontsize=6.5, color="#555")
    arrow((2.2, 2.6), (3.0, 1.0), "simulate")
    arrow((5.2, 4.2), (6.0, 3.9), "cost(a,b)")
    arrow((5.2, 2.7), (6.0, 3.2), "risk costs")
    arrow((4.1, 1.5), (4.1, 2.2), "")
    arrow((5.2, 1.0), (6.0, 1.6), "evasion")
    arrow((5.2, 0.9), (6.2, 3.0), "routes")
    arrow((8.0, 3.6), (8.4, 3.2), "")
    save_fig(fig, "P0_architecture", "The control tower: every task calls the OEL core")
