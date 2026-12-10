"""Part E - Streamlit UI.   Run:  python -m streamlit run app.py

Shows the grid, tunnels, one-way streets, the planned route and the rival; lets the user pick
the algorithm / heuristic and change every instance parameter live.  The full names and CMS
IDs of all members are shown on every screen."""
from __future__ import annotations

import copy
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import MEMBERS, RESULTS_DIR, TWIST_CAPACITY, TWIST_ONEWAY, TWIST_TUNNELS, Settings, load_instance, stamp
from src import search
from src.game import AgentEval, EvalWeights, GameSearch
from src.heuristics import HEURISTIC_LABELS, HeuristicFactory
from src.peas import AGENT_TYPE, environment_classification, peas
from src.problem import DeliveryProblem
from src.render import draw_world
from src.simulate import Simulator
from src.world import DIR_NAMES, TERRAINS, World

st.set_page_config(page_title="CS-370 OEL - Delivery Agent", layout="wide")

# ----------------------------------------------------------------------------- stamp banner
st.markdown(
    f"""<div style="background:#0b3d91;color:white;padding:8px 14px;border-radius:6px;
    font-size:15px;margin-bottom:6px"><b>CS-370 OEL - Autonomous Delivery Agent</b><br>
    {' &nbsp;|&nbsp; '.join(f'<b>{n}</b> ({c})' for n, c in MEMBERS)}</div>""",
    unsafe_allow_html=True)

inst, grid = load_instance()

# ----------------------------------------------------------------------------- sidebar
sb = st.sidebar
sb.markdown(f"**Instance `{inst['instance_id']}`**  \n{stamp()}")
sb.header("Live parameters")
slip = sb.slider("Slip probability", 0.0, 0.6, float(inst["slip_probability"]), 0.01)
rival_depth = sb.slider("Rival search depth", 1, 6, int(inst["adversary_search_depth"]))
capacity = sb.slider("Van capacity (our twist)", 1, len(inst["delivery_stops"]), 3)
tunnel_cost = sb.slider("Teleport cost", 1, 20, 4)
tw_t = sb.checkbox("Teleport tunnels", True)
tw_o = sb.checkbox("One-way streets", True)
tw_c = sb.checkbox("Van capacity", True)
with sb.expander("Move depot / stops"):
    start_txt = st.text_input("Depot r,c", f"{inst['start'][0]},{inst['start'][1]}")
    stop_txt = {}
    for i, s in enumerate(inst["delivery_stops"]):
        stop_txt[i + 1] = st.text_input(f"Stop {i + 1} r,c", f"{s[0]},{s[1]}", key=f"stop{i}")


def parse(txt):
    r, c = (int(x) for x in txt.replace("(", "").replace(")", "").split(","))
    return (r, c)


settings = Settings(slip_probability=slip, rival_depth=rival_depth, capacity=capacity, tunnel_cost=tunnel_cost)
settings.twists_enabled = {TWIST_TUNNELS: tw_t, TWIST_ONEWAY: tw_o, TWIST_CAPACITY: tw_c}
try:
    st0 = parse(start_txt)
    settings.start = st0 if list(st0) != list(inst["start"]) else None
    for sid, txt in stop_txt.items():
        cell = parse(txt)
        if list(cell) != list(inst["delivery_stops"][sid - 1]):
            settings.stop_overrides[sid] = cell
except Exception:
    st.error("Cells must be written as 'row,col'.")
    st.stop()


@st.cache_resource(show_spinner="Building the world (twists, graph) ...")
def get_world(key: str):
    s = Settings(**json.loads(key))
    s.stop_overrides = {int(k): tuple(v) for k, v in s.stop_overrides.items()}
    s.start = tuple(s.start) if s.start else None
    return World(inst, grid, s)


try:
    world = get_world(settings.to_json())
except ValueError as e:
    st.error(f"Invalid parameters: {e}")
    st.stop()

tabs = st.tabs(["Route planner", "Rival & simulation", "Game search", "LLM dispatcher",
                "PEAS / environment", "Results"])

# ============================================================================= tab 1
with tabs[0]:
    c1, c2 = st.columns([1, 2.1])
    with c1:
        alg = st.selectbox("Algorithm", ["A*", "Weighted A*", "Greedy best-first", "UCS", "BFS", "IDS", "DLS"])
        hname = st.selectbox("Heuristic", list(HEURISTIC_LABELS), index=list(HEURISTIC_LABELS).index("tdm"),
                             format_func=lambda k: HEURISTIC_LABELS[k],
                             disabled=alg in ("UCS", "BFS", "IDS", "DLS"))
        wgt = st.slider("Weight w (WA*)", 1.0, 5.0, 2.0, 0.25, disabled=alg != "Weighted A*")
        n_stops = len(world.stops)
        subset = st.multiselect("Deliver only these stops", list(range(1, n_stops + 1)),
                                default=list(range(1, n_stops + 1)))
        first = st.multiselect("Deliver these first (in order)", subset)
        last = st.selectbox("Deliver last", [None] + subset)
        avoid = st.multiselect("Avoid terrain", TERRAINS)
        use_t = st.checkbox("Allow tunnels in this plan", True)
        limit = st.number_input("DLS limit / IDS max depth", 1, 200, 30)
        budget = st.number_input("Node budget (IDS/DLS)", 10_000, 5_000_000, 500_000, step=50_000)
        go = st.button("Plan route", type="primary")
    with c2:
        if go:
            try:
                p = DeliveryProblem(world, subset=[k - 1 for k in subset], order_first=[k - 1 for k in first],
                                    last=None if last is None else last - 1, avoid_terrain=avoid, use_tunnels=use_t)
                h = HeuristicFactory(p).make(hname)
                with st.spinner("Searching ..."):
                    if alg == "A*":
                        r = search.astar(p, h)
                    elif alg == "Weighted A*":
                        r = search.astar(p, h, weight=wgt)
                    elif alg == "Greedy best-first":
                        r = search.greedy(p, h)
                    elif alg == "UCS":
                        r = search.ucs(p)
                    elif alg == "BFS":
                        r = search.bfs(p)
                    elif alg == "IDS":
                        r = search.ids(p, max_depth=int(limit), node_budget=int(budget))
                    else:
                        r = search.dls(p, int(limit), node_budget=int(budget))
                st.session_state["plan"] = (p, r, alg)
            except Exception as e:
                st.error(str(e))
        if "plan" in st.session_state:
            p, r, alg_used = st.session_state["plan"]
            if p.world is not world:
                st.info("Parameters changed - press *Plan route* again.")
            m = st.columns(5)
            m[0].metric("Cost", f"{r.cost:g}" if r.found else "-")
            m[1].metric("Moves", r.steps if r.found else "-")
            m[2].metric("Nodes expanded", f"{r.expanded:,}")
            m[3].metric("Peak stored", f"{r.peak_stored:,}")
            m[4].metric("Runtime", f"{1e3 * r.runtime_s:.1f} ms")
            if r.found:
                st.write(f"**Delivery order:** {p.delivery_order(r.states)} | "
                         f"teleports: {sum(a == 4 for a in r.actions)} | "
                         f"depot reloads: {sum(1 for s in r.states[1:-1] if s[0] == p.depot)}")
            else:
                st.warning(f"No route: status = {r.status}")
            fig, ax = plt.subplots(figsize=(7.4, 7.8))
            draw_world(p.world, ax, route=p.path_cells(r.states) if r.found else None,
                       title=f"{alg_used}: cost {r.cost:g}" if r.found else alg_used)
            st.pyplot(fig, clear_figure=True)
        else:
            fig, ax = plt.subplots(figsize=(7.4, 7.8))
            draw_world(world, ax, title=f"Instance {inst['instance_id']} ({world.n}x{world.n})")
            st.pyplot(fig, clear_figure=True)

# ============================================================================= tab 2
with tabs[1]:
    c1, c2 = st.columns([1, 2.1])
    with c1:
        policy = st.selectbox("Our agent", ["alphabeta", "minimax", "expectimax", "planner"],
                              format_func={"alphabeta": "Alpha-Beta (ours)", "minimax": "Minimax",
                                           "expectimax": "Expectiminimax (slip-aware)",
                                           "planner": "Planner only (ignores rival)"}.get)
        seed = st.number_input("Episode seed", 0, 10_000, 7)
        tuned_path = os.path.join(RESULTS_DIR, "partC_summary.json")
        tuned = EvalWeights()
        if os.path.exists(tuned_path):
            tuned = EvalWeights(**json.load(open(tuned_path, encoding="utf-8"))["tuned_weights"])
        st.caption("Evaluation weights (tuned values pre-loaded)")
        w_prog = st.slider("w progress", 0.0, 5.0, tuned.progress, 0.1)
        w_safe = st.slider("w safety", 0.0, 8.0, tuned.safety, 0.1)
        w_mob = st.slider("w mobility", 0.0, 4.0, tuned.mobility, 0.1)
        w_tun = st.slider("w tunnel", 0.0, 4.0, tuned.tunnel, 0.1)
        w_ter = st.slider("w terrain", 0.0, 2.0, tuned.terrain, 0.1)
        agent_depth = st.slider("Our Alpha-Beta depth (plies)", 1, 6, world.settings.agent_depth)
        if st.button("Run episode", type="primary"):
            w2 = copy.copy(world)
            w2.settings = copy.copy(world.settings)
            w2.settings.agent_depth = agent_depth
            sim = Simulator(w2, EvalWeights(w_prog, w_safe, w_mob, w_tun, w_ter), policy=policy,
                            seed=int(seed), record=True)
            with st.spinner("Simulating ..."):
                st.session_state["episode"] = (sim.run(), w2)
    with c2:
        if "episode" in st.session_state:
            res, w2 = st.session_state["episode"]
            m = st.columns(6)
            m[0].metric("Outcome", res.outcome.upper())
            m[1].metric("Cost", f"{res.cost:g}")
            m[2].metric("Steps", res.steps)
            m[3].metric("Slips", res.slips)
            m[4].metric("Replans", res.replans)
            m[5].metric("Delivered", f"{res.delivered}/{len(w2.stops)}")
            st.caption(f"planned cost {res.planned_cost:g} | Alpha-Beta turns {res.engaged_turns} | "
                       f"game nodes {res.game_nodes:,} | teleports {res.teleports} | "
                       f"losses right after slip: {res.capture_after_slip}")
            if res.trace:
                t = st.slider("Time step", 1, len(res.trace), len(res.trace))
                tr = res.trace[:t]
                delivered = [k + 1 for k in range(len(w2.stops)) if (tr[-1]["mask"] >> k) & 1]
                fig, ax = plt.subplots(figsize=(7.4, 7.8))
                draw_world(w2, ax, trail=[w2.depot] + [x["agent"] for x in tr],
                           rival_trail=[x["rival"] for x in tr], agent=tr[-1]["agent"], rival=tr[-1]["rival"],
                           delivered=delivered,
                           title=f"step {t}: load {tr[-1]['load']}, cost {tr[-1]['cost']:g}"
                                 f"{'  (SLIP)' if tr[-1]['slipped'] else ''}{'  [Alpha-Beta]' if tr[-1]['engaged'] else ''}")
                st.pyplot(fig, clear_figure=True)
        else:
            st.info("Choose an agent and press **Run episode**. Green = our van, black X = chaser.")

# ============================================================================= tab 3
with tabs[2]:
    st.subheader("Minimax vs Alpha-Beta on the reduced game")
    st.caption(stamp())
    c = st.columns(4)
    ar = c[0].text_input("Van cell r,c", "22,10")
    rr = c[1].text_input("Rival cell r,c", "24,11")
    tid = c[2].selectbox("Target", list(range(1, len(world.stops) + 1)) + ["depot"])
    maxd = c[3].slider("Max depth", 2, 7, max(world.rival_depth, 5))
    if st.button("Compare node counts"):
        try:
            a, r = parse(ar), parse(rr)
            p = DeliveryProblem(world)
            hf = HeuristicFactory(p)
            k = len(world.stops) if tid == "depot" else tid - 1
            ev = AgentEval(world, EvalWeights())
            ev.set_target(hf.D[k])
            rows = []
            for d in range(2, maxd + 1):
                g1 = GameSearch(world, ev, window=world.settings.game_window, ordering=True)
                g0 = GameSearch(world, ev, window=world.settings.game_window, ordering=False)
                am, vm, nm = g1.decide_agent(a, r, world.cell(hf.nodes[k]), d, "minimax")
                aa, va, na = g1.decide_agent(a, r, world.cell(hf.nodes[k]), d, "alphabeta")
                _, vn, nn = g0.decide_agent(a, r, world.cell(hf.nodes[k]), d, "alphabeta")
                rows.append({"depth": d, "minimax nodes": nm, "AB natural": nn, "AB our ordering": na,
                             "saved %": round(100 * (1 - na / nm), 1), "best move": DIR_NAMES[aa] if aa < 5 else "WAIT",
                             "value": round(va, 2), "same value": abs(vm - va) < 1e-6})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        except Exception as e:
            st.error(str(e))

# ============================================================================= tab 4
with tabs[3]:
    st.subheader("LLM dispatcher (local Ollama model)")
    st.caption(stamp())
    from src.llm_agent import format_trace, ollama_available, run_dispatcher
    from src.dispatcher import make_requests
    reqs = make_requests(world)
    c1, c2 = st.columns([1, 1])
    with c1:
        model = st.selectbox("Model", [world.settings.llm_model, world.settings.llm_compare_model, "gemma4:12b"])
        validate = st.checkbox("Validation layer ON", True)
        preset = st.selectbox("Example request", [r["text"] for r in reqs])
        text = st.text_area("Dispatcher request", preset, height=90)
        ok = ollama_available(world.settings.llm_url, model)
        st.write("Ollama:", "available" if ok else "not running / model missing")
        if st.button("Send to LLM", type="primary", disabled=not ok):
            with st.spinner("The LLM is thinking and calling tools ..."):
                final, trace, tools, secs = run_dispatcher(world, text, model, url=world.settings.llm_url,
                                                           validate=validate)
            st.session_state["llm"] = (final, trace, tools, secs)
    with c2:
        if "llm" in st.session_state:
            final, trace, tools, secs = st.session_state["llm"]
            st.success(final or "(no final answer)")
            st.caption(f"{len(tools.calls)} tool calls in {secs:.1f} s")
            st.code(format_trace(trace, final), language="text")
            if tools.last_plan is not None and tools.last_plan.found:
                fig, ax = plt.subplots(figsize=(6.4, 6.8))
                draw_world(world, ax, route=tools.last_problem.path_cells(tools.last_plan.states),
                           title=f"LLM plan: cost {tools.last_plan.cost:g}")
                st.pyplot(fig, clear_figure=True)

# ============================================================================= tab 5
with tabs[4]:
    st.subheader("PEAS")
    st.table(pd.DataFrame(peas(world), columns=["PEAS", "Description"]))
    st.subheader("Environment classification")
    st.table(pd.DataFrame(environment_classification(world), columns=["Property", "Value", "Justification"]))
    st.subheader("Agent type")
    st.write(AGENT_TYPE)
    st.json(world.describe())
    st.caption(stamp())

# ============================================================================= tab 6
with tabs[5]:
    st.subheader("Results produced by `python run_all.py`")
    st.caption(stamp())
    tabs_dir = os.path.join(RESULTS_DIR, "tables")
    files = sorted(glob.glob(os.path.join(tabs_dir, "*.csv")))
    if files:
        f = st.selectbox("Table", [os.path.basename(x) for x in files])
        with open(os.path.join(tabs_dir, f), encoding="utf-8") as fh:
            lines = fh.readlines()
        st.caption(" ".join(l.strip("# \n") for l in lines if l.startswith("#")))
        st.dataframe(pd.read_csv(os.path.join(tabs_dir, f), comment="#"), use_container_width=True)
    figs = sorted(glob.glob(os.path.join(RESULTS_DIR, "figures", "*.png")))
    if figs:
        g = st.selectbox("Figure", [os.path.basename(x) for x in figs])
        st.image(os.path.join(RESULTS_DIR, "figures", g))

st.markdown(f"<hr><center><small>{stamp()}</small></center>", unsafe_allow_html=True)
