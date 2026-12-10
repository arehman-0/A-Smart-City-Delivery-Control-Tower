"""Task 4 experiments - integrated control tower and LLM dispatcher.

T4a  C0 / C1 / C2 over >= 10 (we use 30) simulated days WITH the instance's disruptions:
     on-time rate, total route cost, rival interceptions (mean +/- 95 % CI)
T4b  the same on normal days (no disruptions)
T4c  paired differences C1-C0 and C2-C1 (same days, same weather -> paired t-intervals)
T4d  demo days: a normal day and a disrupted day (logs + timeline figure)
T4e  LLM dispatcher: 10 plain-language requests, local models, validated tool calls
T4f  every failure of the dispatcher (wrong tool / invented value), per model
T4g  fault injection: what the validation layer stops
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.stats import fmt_ci, fmt_rate, mean_ci, wilson
from tower.daysim import CONFIGS, DaySim
from tower.outputs import header, log, save_fig, save_json, save_table, save_text

_W = {}


def _day(job):
    if "tower" not in _W:
        from tower.system import ControlTower
        _W["tower"] = ControlTower(job["settings"])
    T = _W["tower"]
    sim = DaySim(T, job["day"], job["config"], events=None if job["events"] else [])
    r = sim.run()
    from tower.risk import corridor_of
    per = {}
    for pid, p in sim.parcels.items():          # fairness check: service quality per corridor
        z = corridor_of(p.cell, T.city.n)
        d = per.setdefault(z, [0, 0])
        d[1] += 1
        d[0] += int(pid in sim.delivered and sim.delivered[pid][1] == "on_time")
    return {"per_corridor": per, "config": job["config"], "day": job["day"], "events": job["events"], "weather": r.weather,
            "parcels": r.parcels, "on_time": r.on_time, "on_time_rate": r.on_time_rate,
            "late": r.late, "early": r.early, "undelivered": r.undelivered,
            "route_cost": r.route_cost, "nominal_cost": r.nominal_cost,
            "interceptions": r.interceptions, "slips": r.slips, "replans": r.replans,
            "reschedules": r.reschedules, "csp_time": r.csp_time_s, "sim_time": r.sim_time_s}


def run(tower, quick=False, workers=None, rerun_llm=False, models=None, skip_llm=False):
    header("TASK 4 - Integrated control tower: C0 / C1 / C2 over simulated days + LLM dispatcher")
    P = tower.project
    n_days = 10 if quick else tower.settings.n_days
    workers = workers or max(2, (os.cpu_count() or 4) - 2)
    jobs = [{"config": c, "day": d, "events": ev, "settings": tower.settings}
            for ev in (True, False) for c in CONFIGS for d in range(n_days)]
    log(f"simulating {len(jobs)} days ({n_days} per configuration x 2 scenarios) on {workers} workers")
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_day, jobs, chunksize=1))
    corridor_table(out)
    for o in out:
        o.pop("per_corridor", None)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(_tables(), "T4_days_raw.csv"), index=False)
    for ev, name in [(True, "T4a_configs_disruptions"), (False, "T4b_configs_normal")]:
        rows = []
        for c in CONFIGS:
            sub = df[(df.config == c) & (df.events == ev)]
            rows.append({"config": c, "description": CONFIGS[c], "days": len(sub),
                         "on-time rate %": fmt_ci(100 * sub.on_time_rate),
                         "total route cost": fmt_ci(sub.route_cost, 0),
                         "interceptions": fmt_ci(sub.interceptions, 2),
                         "late": fmt_ci(sub.late), "early": fmt_ci(sub.early),
                         "undelivered": fmt_ci(sub.undelivered),
                         "reschedules": fmt_ci(sub.reschedules)})
        save_table(pd.DataFrame(rows), name,
                   f"Task 4: configurations over {n_days} simulated days "
                   f"({'with the 3 instance disruptions' if ev else 'no disruptions'}), mean +/- 95% CI")
    # paired differences
    prow = []
    for ev in (True, False):
        for a, b in [("C1", "C0"), ("C2", "C1"), ("C2", "C0")]:
            A = df[(df.config == a) & (df.events == ev)].sort_values("day")
            B = df[(df.config == b) & (df.events == ev)].sort_values("day")
            for metric, scale in [("on_time_rate", 100), ("route_cost", 1), ("interceptions", 1),
                                  ("late", 1)]:
                d = scale * (A[metric].values - B[metric].values)
                m, h = mean_ci(d)
                prow.append({"scenario": "disruptions" if ev else "normal", "difference": f"{a} - {b}",
                             "metric": metric + (" (%)" if scale == 100 else ""), "mean": m, "95% CI": h,
                             "significant": "yes" if abs(m) > h else "no"})
    save_table(pd.DataFrame(prow), "T4c_paired_differences",
               "Task 4: paired differences between configurations (same days, same weather, same parcels)",
               floatfmt=2)
    _fig_configs(df)

    demo_days(tower)
    if not skip_llm:
        llm_part(tower, models or [tower.settings.llm_model, tower.settings.llm_compare_model],
                 rerun=rerun_llm, quick=quick)
    save_json({"days": out}, "t4_summary")
    return df


def corridor_table(out):
    """Ethics safeguard: on-time rate per corridor, so a service gap between neighbourhoods is visible."""
    from tower.risk import CORRIDORS
    rows = []
    for c in CONFIGS:
        row = {"config": c}
        for z in CORRIDORS:
            k = sum(o["per_corridor"].get(z, [0, 0])[0] for o in out if o["config"] == c and o["events"])
            n = sum(o["per_corridor"].get(z, [0, 0])[1] for o in out if o["config"] == c and o["events"])
            row[z] = fmt_rate(k, n) if n else "-"
        rows.append(row)
    save_table(pd.DataFrame(rows), "T4h_on_time_by_corridor",
               "Task 4: on-time rate per corridor (days with disruptions) - fairness check")


def _tables():
    from tower.outputs import TAB_DIR
    return TAB_DIR


# ----------------------------------------------------------------------------- demo days
def demo_days(tower, day=0):
    """A normal day and a disrupted day with the full system (C2): logs + timeline."""
    res = {}
    for name, ev in [("normal_day", []), ("disrupted_day", None)]:
        r = DaySim(tower, day, "C2", events=ev, record=True).run()
        res[name] = r
        lines = [f"{name}: day {day}, config C2, weather {r.weather}",
                 f"on-time {r.on_time}/{r.parcels} ({100 * r.on_time_rate:.1f}%), late {r.late}, "
                 f"undelivered {r.undelivered}, route cost {r.route_cost:.0f}, "
                 f"interceptions {r.interceptions}, reschedules {r.reschedules}", ""] + r.log
        save_text("\n".join(lines), f"T4d_{name}_log")
    _fig_timeline(tower, res)
    return res


# ----------------------------------------------------------------------------- LLM
def llm_part(tower, models, rerun=False, quick=False):
    from tower.dispatcher import DispatcherTools, direct_baseline, make_requests, score_request
    from tower.llm import (cache_key, format_trace, load_cache, ollama_available, replay,
                           run_request, save_cache)
    reqs = make_requests(tower)
    cache = load_cache()
    runs = cache.setdefault("runs", {})
    for model in models:
        have = all(cache_key(tower, model, r["id"], True) in runs for r in reqs)
        if (rerun or (not have and not quick)) and ollama_available(tower.settings.llm_url, model):
            for r in reqs:
                key = cache_key(tower, model, r["id"], True)
                if key in runs and not rerun:
                    continue
                log(f"LLM {model}: request {r['id']}")
                final, trace, tools, sec = run_request(tower, r["text"], model, tower.settings.llm_url)
                runs[key] = {"model": model, "request": r["id"], "text": r["text"], "final": final,
                             "trace": trace, "seconds": sec}
                save_cache(cache)
        elif not have:
            log(f"[Task 4] no cached LLM runs for {model} with these parameters - skipped "
                "(add --rerun-llm to query the local model, about 3 min per model)")
    rows, fails, summ = [], [], []
    traces = []
    for model in models:
        mrows = []
        for r in reqs:
            key = cache_key(tower, model, r["id"], True)
            if key not in runs:
                continue
            e = runs[key]
            tools = replay(tower, e, validate=True)
            sc = score_request(r, tools, e["final"])
            calls = [f"{a['tool']}({json.dumps(a['args'])})" for st in e["trace"] for a in st.get("actions", [])]
            row = {"model": model, "id": r["id"], "request": r["text"][:70],
                   "tool calls": " ; ".join(calls) or "(none)", "success": "yes" if sc["success"] else "NO",
                   "wrong tool": "yes" if sc["wrong_tool"] else "",
                   "invented / invalid values": sc["invented_values"],
                   "seconds": round(e["seconds"], 1), "answer": (e["final"] or "")[:160]}
            rows.append(row)
            mrows.append((sc, e))
            if sc["wrong_tool"] or sc["invented_values"] or not sc["success"]:
                kind = []
                if sc["wrong_tool"]:
                    kind.append("wrong tool")
                if sc["invented_values"]:
                    kind.append(f"invented value(s) x{sc['invented_values']} (rejected by validator)")
                if sc["wrong_args"] and not r.get("invalid"):
                    kind.append("wrong / missing arguments")
                if not kind:
                    kind.append("answer did not refuse the impossible request")
                fails.append({"model": model, "id": r["id"], "request": r["text"][:80],
                              "failure": "; ".join(kind), "calls": " ; ".join(calls)[:200],
                              "validator errors": " | ".join(x["error"] for x in tools.invented)[:200]})
            if r["id"] in (1, 8) and model == models[0]:
                traces.append(f"### {model} - request {r['id']}: {r['text']}\n" + format_trace(e["trace"], e["final"]))
        if mrows:
            k = sum(sc["success"] for sc, _ in mrows)
            p, lo, hi = wilson(k, len(mrows))
            summ.append({"model": model, "requests": len(mrows),
                         "success": f"{k}/{len(mrows)} ({100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}])",
                         "wrong tool": sum(sc["wrong_tool"] for sc, _ in mrows),
                         "invented values caught": sum(sc["invented_values"] for sc, _ in mrows),
                         "tool calls": sum(sc["n_calls"] for sc, _ in mrows),
                         "mean s / request": round(float(np.mean([e["seconds"] for _, e in mrows])), 1)})
    if rows:
        save_table(pd.DataFrame(rows), "T4e_dispatcher_requests",
                   "Task 4: LLM dispatcher on 10 plain-language requests (local Ollama models, "
                   "temperature 0, arguments validated before execution)")
        save_table(pd.DataFrame(summ), "T4e_dispatcher_summary", "Task 4: dispatcher summary per model")
        save_table(pd.DataFrame(fails) if fails else pd.DataFrame([{"model": "-", "failure": "none"}]),
                   "T4f_dispatcher_failures",
                   "Task 4: every case where the LLM chose a wrong tool, invented a value or failed")
        save_text("\n\n".join(traces), "T4e_dispatcher_traces")
    fault_injection(tower)


def fault_injection(tower):
    """The same faulty arguments an LLM produced (or could produce), with and without the
    validation layer: 'silent' = executed and returned a plausible but wrong answer."""
    from tower.dispatcher import DispatcherTools
    faults = [("plan_route", {"stops": [9, 2]}, "invented stop 9"),
              ("plan_route", {"stops": [0, 2]}, "stop 0 (off-by-one) -> silently stop 6"),
              ("plan_route", {"stops": [2, 4], "avoid_corridors": ["downtown"]}, "invented corridor"),
              ("query_risk", {"corridor": "east", "slot": 12}, "slot outside the day"),
              ("query_risk", {"corridor": "east", "weather": "snowy"}, "unknown weather"),
              ("reschedule", {"event": "vehicle_breakdown", "slot": 3, "target": 7}, "van 7 does not exist"),
              ("reschedule", {"event": "flood", "slot": 3, "target": 1}, "unknown event type"),
              ("simulate", {"config": "C3"}, "unknown configuration"),
              ("plan_route", {"stops": [1, 2], "speed": "fast"}, "unknown argument")]
    rows = []
    for name, args, what in faults:
        res = {}
        for mode in (True, False):
            t = DispatcherTools(tower, validate=mode)
            out = t.call(name, args)
            if isinstance(out, dict) and "error" in out:
                res[mode] = "rejected" if mode else ("crash" if "failed" in out["error"] else "error")
            else:
                res[mode] = "SILENT (wrong answer)"
        rows.append({"tool": name, "arguments": json.dumps(args), "fault": what,
                     "without validation": res[False], "with validation": res[True]})
    df = pd.DataFrame(rows)
    save_table(df, "T4g_fault_injection",
               "Task 4: fault injection - faulty tool arguments with and without the validation layer")
    return df


# ----------------------------------------------------------------------------- figures
def _fig_configs(df):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2))
    for ax, (metric, lab, sc) in zip(axes, [("on_time_rate", "on-time rate (%)", 100),
                                            ("route_cost", "total route cost", 1),
                                            ("interceptions", "interceptions / day", 1)]):
        for j, (ev, col, name) in enumerate([(True, "#d95f02", "with disruptions"),
                                             (False, "#1b9e77", "normal days")]):
            ms, hs = [], []
            for c in CONFIGS:
                m, h = mean_ci(sc * df[(df.config == c) & (df.events == ev)][metric])
                ms.append(m); hs.append(h)
            ax.bar(np.arange(3) + (j - 0.5) * 0.38, ms, 0.38, yerr=hs, capsize=3, color=col, label=name)
        ax.set_xticks(range(3), list(CONFIGS))
        ax.set_title(lab, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=7)
    save_fig(fig, "T4a_configs", "Task 4: C0 / C1 / C2 (mean, 95% CI)")


def _fig_timeline(tower, res):
    import matplotlib.pyplot as plt
    P = tower.project
    L = P.settings.slot_length
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.6), sharex=True)
    for ax, (name, r) in zip(axes, res.items()):
        col = {"on_time": "#1b9e77", "late": "#d95f02", "early": "#7570b3"}
        for d in r.deliveries:
            ax.scatter(d["time"] / L, d["van"], c=col[d["status"]], s=22, edgecolors="k", lw=0.3)
        for e in r.events:
            s = int(e.split(":")[0].split()[1])
            ax.axvline(s, color="red", ls="--", lw=1)
            ax.text(s + 0.05, P.fleet_size - 0.4, e.split(": ")[1], fontsize=6, color="red")
        ax.set_yticks(range(P.fleet_size), [f"V{v}" for v in range(P.fleet_size)])
        ax.set_title(f"{name.replace('_', ' ')}: on-time {r.on_time}/{r.parcels}, late {r.late}, "
                     f"undelivered {r.undelivered}, interceptions {r.interceptions}", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.6, P.fleet_size - 0.2)
    axes[-1].set_xlabel("time (slots)")
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in
                            {"on time": "#1b9e77", "late": "#d95f02", "early": "#7570b3"}.items()],
                   fontsize=7, loc="lower right")
    save_fig(fig, "T4d_demo_timeline", "Task 4: deliveries over a normal and a disrupted day (C2)")
