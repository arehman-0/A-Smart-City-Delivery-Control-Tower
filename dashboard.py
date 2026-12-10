"""Semester project - Smart City Delivery Control Tower dashboard (Streamlit).

    python -m streamlit run dashboard.py        (the OEL UI is still:  python -m streamlit run app.py)

Shows the map, routes, schedule, risk values, the rival and the dispatcher.  Every screen
carries the full names and CMS IDs of the group; every instance parameter can be changed live.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import MEMBERS, stamp
from src.render import draw_world
from tower.pconfig import DISRUPTION_TYPES, PROJECT_RESULTS, ProjectSettings, load_project_instance
from tower.risk import CORRIDORS, NODES, STATES, WEATHER, corridor_grid, rush_slots

st.set_page_config(page_title="CS-370 Control Tower", layout="wide")
st.markdown(
    f"""<div style="background:#0b3d91;color:white;padding:8px 14px;border-radius:6px;
    font-size:15px;margin-bottom:6px"><b>CS-370 Semester Project - Smart City Delivery Control Tower</b><br>
    {' &nbsp;|&nbsp; '.join(f'<b>{n}</b> ({c})' for n, c in MEMBERS)}</div>""",
    unsafe_allow_html=True)

inst, _grid, ext = load_project_instance()

# ----------------------------------------------------------------------------- sidebar
sb = st.sidebar
sb.markdown(f"**Instance `{inst['instance_id']}`**  \n{stamp()}")
sb.header("Live parameters")
fleet = sb.slider("Fleet size", 1, 6, ext["fleet_size"])
cap = sb.slider("Vehicle capacity", 1, 10, ext["vehicle_capacity"])
parcels = sb.slider("Parcels per day", 10, 80, ext["parcels_per_day"])
slots = sb.select_slider("Time slots per day", [6, 8, 10, 12, 14], ext["horizon_slots"])
window = sb.slider("Time-window width (slots)", 1, 5, ext["time_window_width_slots"])
bays = sb.slider("Charging bays", 1, 4, ext["charging_bays"])
lam = sb.slider("Risk factor lambda", 0.0, 3.0, float(ext["risk_lambda"]), 0.01)
slip = sb.slider("Slip probability", 0.0, 0.5, float(inst["slip_probability"]), 0.01)
rdepth = sb.slider("Rival search depth", 1, 5, int(inst["adversary_search_depth"]))
with sb.expander("Disruption events"):
    ev_txt = st.text_area("one per line: slot:type:target",
                          "\n".join(f"{e['slot']}:{e['type']}:{e['target']}" for e in ext["disruptions"]),
                          help=f"types: {DISRUPTION_TYPES}")


def parse_events(txt):
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        s, k, t = line.split(":")
        if k not in DISRUPTION_TYPES:
            raise ValueError(f"unknown event type {k}")
        out.append({"slot": int(s), "type": k, "target": int(t)})
    return out


try:
    events = parse_events(ev_txt)
except Exception as e:
    sb.error(f"events: {e}")
    events = ext["disruptions"]

key = json.dumps({"f": fleet, "c": cap, "p": parcels, "h": slots, "w": window, "b": bays, "l": lam,
                  "s": slip, "d": rdepth, "e": events}, sort_keys=True)


@st.cache_resource(show_spinner="Building the control tower (instance, planner, Bayesian network) ...")
def get_tower(key: str):
    from tower.system import ControlTower
    k = json.loads(key)
    s = ProjectSettings(fleet_size=k["f"], vehicle_capacity=k["c"], parcels_per_day=k["p"],
                        horizon_slots=k["h"], time_window_width_slots=k["w"], charging_bays=k["b"],
                        risk_lambda=k["l"], disruptions=k["e"], bn_days=2000)
    s.oel.slip_probability = k["s"]
    s.oel.rival_depth = k["d"]
    return ControlTower(s)


try:
    T = get_tower(key)
except Exception as e:
    st.error(f"Could not build the instance with these parameters: {e}")
    st.stop()
P, city = T.project, T.city
W = city.world
sb.caption(f"Effective: {P.fleet_size} vans, C={P.capacity}, {P.parcels_per_day} parcels, "
           f"H={P.horizon}, bays={P.bays}, lambda={P.risk_lambda}, slip={W.slip}, rival depth {W.rival_depth}")


def stamp_fig(fig):
    fig.text(0.5, 0.005, stamp(), ha="center", va="bottom", fontsize=6.5, color="#333")
    return fig


def base_map(ax, show_corridors=False, risk=None):
    draw_world(W, ax=ax, show_stamp=False)
    if risk is not None:
        ax.imshow(risk, cmap="Reds", alpha=0.30, vmin=0, vmax=1, zorder=2)
    if show_corridors:
        zone = corridor_grid(W.n)
        cols = {"north": "#1f77b4", "south": "#2ca02c", "east": "#d62728", "west": "#9467bd",
                "centre": "#ff7f0e"}
        for z in CORRIDORS:
            rr, cc = np.nonzero(zone == z)
            ax.scatter(cc, rr, s=2, c=cols[z], alpha=0.25, marker="s", zorder=3)


def draw_path(ax, cells, col, lab, lw=2.4):
    seg, first = [cells[0]], True
    for p_, q_ in zip(cells[:-1], cells[1:]):
        if abs(p_[0] - q_[0]) + abs(p_[1] - q_[1]) > 1:
            ax.plot([c[1] for c in seg], [c[0] for c in seg], color=col, lw=lw, zorder=6,
                    label=lab if first else None)
            ax.plot([p_[1], q_[1]], [p_[0], q_[0]], color=col, lw=1.2, ls="--", zorder=6)
            first, seg = False, [q_]
        else:
            seg.append(q_)
    ax.plot([c[1] for c in seg], [c[0] for c in seg], color=col, lw=lw, zorder=6,
            label=lab if first else None)


tabs = st.tabs(["City & routes", "Schedule (CSP)", "Risk (Bayes net)", "Rival game",
                "Daily simulation", "Dispatcher (LLM)", "Results"])

# ============================================================================= 1 routes
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("Route planner (OEL core)")
        stops = st.multiselect("Stops", list(range(1, len(W.stops) + 1)), [1, 3, 5])
        first = st.multiselect("Deliver first (in order)", stops, [])
        slot = st.slider("Slot", 0, P.horizon - 1, sorted(rush_slots(P.horizon))[0])
        weather = st.selectbox("Weather", WEATHER, 1)
        compare = st.checkbox("Compare plain vs risk-aware costs", True)
        corr = st.checkbox("Show corridors", False)
        st.caption(f"Rush-hour slots: {sorted(rush_slots(P.horizon))}")
    with c2:
        if stops:
            from tower.dispatcher import DispatcherTools
            tl = DispatcherTools(T)
            fig, ax = plt.subplots(figsize=(7.5, 7.5))
            pm = T.riskmap.p_map(weather, slot) if compare else None
            base_map(ax, corr, pm)
            rows = []
            for ra, col in ([(False, "#1f78b4"), (True, "#e31a1c")] if compare else [(False, "#1f78b4")]):
                out = tl.plan_route(stops, first, (), ra, slot, weather)
                if out["found"]:
                    draw_path(ax, tl.last_route.cells, col, "risk-aware (C2)" if ra else "plain (C1)")
                    rows.append({"costs": "risk-aware" if ra else "plain", **{k: out[k] for k in
                                 ("order", "nominal_cost", "planned_cost", "steps", "corridors_crossed",
                                  "tunnels_used")}})
            ax.legend(loc="lower right", fontsize=8)
            st.pyplot(stamp_fig(fig))
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ============================================================================= 2 CSP
with tabs[1]:
    from tower.csp import FleetCSP, schedule_table
    from tower.parcels import daily_parcels, stress_parcels
    st.subheader("Fleet scheduling CSP: X_p = (vehicle, slot), rules (a)-(f)")
    c1, c2, c3 = st.columns(3)
    day = c1.number_input("Day", 0, 365, 0)
    which = c2.selectbox("Instance", ["daily", "stress"])
    method = c3.selectbox("Solver", ["Backtracking + MRV + FC + LCV", "Backtracking + MRV + FC",
                                     "Backtracking + MRV", "Backtracking", "Min-conflicts"])
    if st.button("Solve", key="csp_btn"):
        ps = daily_parcels(P, city, day) if which == "daily" else stress_parcels(P, city)
        csp = FleetCSP(P, city, ps)
        if method == "Min-conflicts":
            r = csp.min_conflicts(max_steps=50000, time_limit=60)
        else:
            r = csp.backtracking(mrv="MRV" in method, fc="FC" in method, lcv="LCV" in method,
                                 max_assignments=100000, time_limit=60)
        st.session_state["csp_res"] = (csp, r, ps)
    if "csp_res" in st.session_state:
        csp, r, ps = st.session_state["csp_res"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Solved", "yes" if r.solved else f"no ({r.status})")
        m2.metric("Assignments tried", f"{r.assignments_tried:,}")
        m3.metric("Run time", f"{r.runtime_s:.3f} s")
        m4.metric("Violations", len(csp.violations(r.assignment)) if r.assignment else "-")
        if r.assignment:
            st.dataframe(pd.DataFrame(schedule_table(csp, r.assignment)), use_container_width=True)
        with st.expander("Parcels"):
            st.dataframe(pd.DataFrame([p.as_dict() for p in ps]), use_container_width=True)
    p = os.path.join(PROJECT_RESULTS, "tables", "T2a_constraints.md")
    if os.path.exists(p):
        with st.expander("Constraint table"):
            st.markdown(open(p, encoding="utf-8").read())

# ============================================================================= 3 risk
with tabs[2]:
    st.subheader("Delivery risk: Bayesian network (CPTs counted from the simulator)")
    c1, c2 = st.columns([1, 1])
    with c1:
        g = os.path.join(PROJECT_RESULTS, "figures", "T3a_bn_graph.png")
        if os.path.exists(g):
            st.image(g)
        var = st.selectbox("Query variable", NODES, NODES.index("Delay"))
        ev = {}
        for n in NODES:
            if n == var:
                continue
            v = st.selectbox(f"evidence {n}", ["(unknown)"] + STATES[n], key=f"ev_{n}")
            if v != "(unknown)":
                ev[n] = v
        N = st.select_slider("Rejection samples", [1000, 10000, 100000], 100000)
        if st.button("Infer"):
            exact = T.bn.exact(var, ev)
            est, acc = T.bn.rejection_sampling(var, ev, N, np.random.default_rng())
            st.dataframe(pd.DataFrame({"state": list(exact), "exact (pgmpy)": list(exact.values()),
                                       f"rejection sampling (N={N:,})": [est[s] for s in exact]}),
                         use_container_width=True)
            st.caption(f"accepted samples: {acc:,} ({100 * acc / N:.1f}%)")
    with c2:
        w2 = st.selectbox("Weather (map)", WEATHER, key="w2")
        s2 = st.slider("Slot (map)", 0, P.horizon - 1, 2, key="s2")
        pz = T.riskmap.p_by_corridor(w2, s2)
        fig, ax = plt.subplots(figsize=(6, 6))
        base_map(ax, False, T.riskmap.p_map(w2, s2))
        ax.set_title(f"P(delay) by corridor - {w2}, slot {s2}"
                     f"{' (rush hour)' if s2 in rush_slots(P.horizon) else ''}", fontsize=9)
        st.pyplot(stamp_fig(fig))
        st.dataframe(pd.DataFrame([{"corridor": z, "P(delay)": round(pz[z], 3),
                                    "cost multiplier 1+lambda*P": round(1 + P.risk_lambda * pz[z], 3)}
                                   for z in CORRIDORS]), use_container_width=True)
        with st.expander("Probability tables"):
            node = st.selectbox("CPT", NODES, key="cpt")
            st.dataframe(pd.DataFrame(T.bn.cpt_rows(node)), use_container_width=True)

# ============================================================================= 4 rival
with tabs[3]:
    from tower.rival import TripGame, Weights
    st.subheader("Rival agent: chaser vs our van (7x7 Minimax / Alpha-Beta)")
    c1, c2 = st.columns([1, 2])
    with c1:
        trip_stops = st.multiselect("Trip stops", list(range(1, len(W.stops) + 1)), [2, 4], key="ts")
        pol = st.selectbox("Van policy", ["alphabeta", "minimax", "planner"])
        depth = st.slider("Van search depth (plies)", 1, 6, P.settings.agent_depth)
        seed = st.number_input("Seed", 0, 10_000, 3)
        st.caption(f"Tuned weights: {T.weights.__dict__}")
        if st.button("Play game") and trip_stops:
            g = TripGame(city, [W.stops[k - 1] for k in trip_stops], weights=T.weights, policy=pol,
                         depth=depth, seed=int(seed), record=True)
            st.session_state["game"] = (g, g.run())
    with c2:
        if "game" in st.session_state:
            g, r = st.session_state["game"]
            st.markdown(f"**Outcome: {r.outcome}** ({r.reason}) - steps {r.steps}, cost {r.cost:.0f}, "
                        f"slips {r.slips}, replans {r.replans} (after slip {r.replans_after_slip}, "
                        f"after evasion {r.replans_after_evasion}), game nodes {r.game_nodes:,}")
            k = st.slider("Step", 0, max(0, len(r.trace) - 1), max(0, len(r.trace) - 1))
            fig, ax = plt.subplots(figsize=(7, 7))
            tr = r.trace[:k + 1]
            draw_world(W, ax=ax, show_stamp=False, trail=[W.depot] + [t["van"] for t in tr],
                       rival_trail=[t["chaser"] for t in tr],
                       agent=tr[-1]["van"] if tr else W.depot, rival=tr[-1]["chaser"] if tr else None)
            st.pyplot(stamp_fig(fig))

# ============================================================================= 5 day sim
with tabs[4]:
    from tower.daysim import CONFIGS, DaySim
    st.subheader("Daily simulation: CSP -> risk-aware routes -> moves (slips, rival) -> reschedule")
    c1, c2, c3, c4 = st.columns(4)
    dday = c1.number_input("Day ", 0, 365, 0)
    cfg = c2.selectbox("Configuration", list(CONFIGS), 2, format_func=lambda c: f"{c}: {CONFIGS[c]}")
    use_ev = c3.checkbox("Disruptions", True)
    weather_override = c4.selectbox("Weather", ["(simulated)"] + WEATHER)
    if st.button("Run day"):
        with st.spinner("simulating the day ..."):
            r = DaySim(T, int(dday), cfg, events=None if use_ev else [], record=True,
                       weather=None if weather_override == "(simulated)" else weather_override).run()
        st.session_state["day"] = r
    if "day" in st.session_state:
        r = st.session_state["day"]
        m = st.columns(6)
        m[0].metric("On-time", f"{100 * r.on_time_rate:.1f}%")
        m[1].metric("Late", r.late)
        m[2].metric("Undelivered", r.undelivered)
        m[3].metric("Route cost", f"{r.route_cost:.0f}")
        m[4].metric("Interceptions", r.interceptions)
        m[5].metric("Reschedules", r.reschedules)
        st.caption(f"weather {r.weather} | events: {r.events or 'none'}")
        if r.frames:
            fi = st.slider("Time", 0, len(r.frames) - 1, len(r.frames) // 3)
            fr = r.frames[fi]
            fig, ax = plt.subplots(figsize=(7, 7))
            base_map(ax, False, T.riskmap.p_map(r.weather, min(P.horizon - 1, int(fr["t"] // P.settings.slot_length))))
            for v, cell in enumerate(fr["vans"]):
                ax.scatter(cell[1], cell[0], s=160, c=f"C{v}", edgecolors="w", zorder=9)
                ax.text(cell[1] + 0.6, cell[0], f"V{v}", fontsize=8, weight="bold", zorder=10)
            for chs in fr["chasers"]:
                ax.scatter(chs[1], chs[0], marker="X", s=170, c="k", edgecolors="red", zorder=9)
            ax.set_title(f"t = {fr['t']:.0f} (slot {int(fr['t'] // P.settings.slot_length)})", fontsize=9)
            st.pyplot(stamp_fig(fig))
        st.dataframe(pd.DataFrame(r.deliveries), use_container_width=True)
        with st.expander("Control-tower log"):
            st.code("\n".join(r.log))

# ============================================================================= 6 LLM
with tabs[5]:
    from tower.dispatcher import DispatcherTools, make_requests
    from tower.llm import format_trace, load_cache, ollama_available, run_request
    st.subheader("LLM dispatcher (local Ollama model, validated tool calls)")
    model = st.selectbox("Model", [P.settings.llm_model, P.settings.llm_compare_model])
    examples = [r["text"] for r in make_requests(T)]
    pick = st.selectbox("Example request", ["(type your own)"] + examples)
    text = st.text_area("Request", "" if pick == "(type your own)" else pick)
    validate = st.checkbox("Validate arguments before execution", True)
    up = ollama_available(P.settings.llm_url, model)
    st.caption("Ollama: " + ("running" if up else "not reachable - showing cached runs only"))
    if st.button("Send", disabled=not (up and text.strip())):
        with st.spinner(f"{model} is thinking ..."):
            st.session_state["llm"] = run_request(T, text, model, P.settings.llm_url, validate=validate)
    if "llm" in st.session_state:
        final, trace, tools, secs = st.session_state["llm"]
        st.success(final or "(no answer)")
        st.caption(f"{secs:.1f} s, {len(tools.calls)} tool call(s), {len(tools.invented)} rejected by the validator")
        st.code(format_trace(trace, final))
    cache = load_cache().get("runs", {})
    if cache:
        with st.expander(f"Cached evaluation runs ({len(cache)})"):
            for k, e in list(cache.items()):
                if e["model"] == model:
                    st.markdown(f"**#{e['request']}** {e['text']}")
                    st.code(format_trace(e["trace"], e["final"])[:3000])

# ============================================================================= 7 results
with tabs[6]:
    st.subheader("Results (results_project/, produced by  python run_all.py)")
    files = sorted(glob.glob(os.path.join(PROJECT_RESULTS, "tables", "*.md")))
    if not files:
        st.info("Run  python run_all.py  first.")
    for f in files:
        with st.expander(os.path.basename(f)[:-3]):
            st.markdown(open(f, encoding="utf-8").read())
    figs = sorted(glob.glob(os.path.join(PROJECT_RESULTS, "figures", "*.png")))
    if figs:
        sel = st.selectbox("Figure", [os.path.basename(f) for f in figs])
        st.image(os.path.join(PROJECT_RESULTS, "figures", sel))

st.markdown(f"<hr><center><small>{stamp()}</small></center>", unsafe_allow_html=True)
