"""Part D - LLM dispatcher experiment.

collect(): runs the 20 requests for each model, with and without the validation layer,
           caching every run (trace, tool calls, executed plans) to results/llm_cache.json.
analyse(): re-scores everything from the cache and writes the tables / figure / traces.

    python -m experiments.partD_llm --collect          # query the local model(s)
    python -m experiments.partD_llm                    # analyse the cache only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR, add_cli_args, settings_from_args, stamp
from src.dispatcher import direct_planner, make_requests, score_run
from src.llm_agent import format_trace, ollama_available, run_dispatcher
from src.outputs import header, log, save_fig, save_json, save_table
from src.stats import fmt_rate, wilson
from src.world import build_world

CACHE = os.path.join(RESULTS_DIR, "llm_cache.json")
MODES = [("validated", True), ("naive", False)]


def world_signature(world) -> str:
    return hashlib.sha256(json.dumps(world.describe(), default=str, sort_keys=True).encode()).hexdigest()[:12]


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {"stamp": stamp(), "runs": {}}


def save_cache(cache):
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1, default=str)


def collect(world, models, rerun=False, url="http://localhost:11434"):
    cache = load_cache()
    sig = world_signature(world)
    reqs = make_requests(world)
    for model in models:
        if not ollama_available(url, model):
            log(f"Ollama model {model} not available - skipping collection")
            continue
        for mode, val in MODES:
            for r in reqs:
                key = f"{sig}|{model}|{mode}|{r['id']}"
                if key in cache["runs"] and not rerun:
                    continue
                final, trace, tools, secs = run_dispatcher(world, r["text"], model, url=url, validate=val)
                cache["runs"][key] = {
                    "model": model, "mode": mode, "req": r["id"], "final": final, "trace": trace,
                    "calls": tools.calls, "seconds": secs,
                    "plan_calls": [{"args": p["args"], "summary": p["summary"],
                                    "states": [list(s) for s in p["states"]]} for p in tools.plan_calls]}
                save_cache(cache)
                sc = score_run(world, r, tools, final, len(tools.calls))
                log(f"{model:12s} {mode:9s} req {r['id']:2d}  success={sc['success']}  "
                    f"calls={sc['tool_calls']}  {secs:5.1f}s")
    return cache


def _tools_from_cache(run):
    plan_calls = [{"args": p["args"], "summary": p["summary"], "states": [tuple(s) for s in p["states"]]}
                  for p in run["plan_calls"]]
    return SimpleNamespace(calls=run["calls"], plan_calls=plan_calls)


def fault_injection(world, cache, sig, n_mut=120, seed=0):
    """D4: every plan_route argument set the LLMs produced + seeded 'hallucination' mutations,
    executed by the naive and the validated executor.  Measures what validation prevents."""
    import numpy as np
    from src.dispatcher import DispatcherTools
    rng = np.random.default_rng(seed)
    base = []
    for k, run in cache["runs"].items():
        if k.startswith(sig):
            for c in run["calls"]:
                if c["tool"] == "plan_route" and isinstance(c.get("args"), dict):
                    base.append(("LLM-generated", dict(c["args"])))
    muts = [("bad stop id", lambda a: {**a, "first_stops": [int(rng.choice([0, 7, 8, -1]))]}),
            ("bad stop id", lambda a: {**a, "stops": [1, int(rng.choice([0, 7, 9]))]}),
            ("unknown terrain", lambda a: {**a, "avoid_terrain": [str(rng.choice(["swamp", "water", "Mud ", "river", "sand"]))]}),
            ("unknown algorithm", lambda a: {**a, "algorithm": str(rng.choice(["dijkstra", "a-star", "dfs", "best"]))}),
            ("off-grid start", lambda a: {**a, "start": [int(rng.integers(38, 60)), int(rng.integers(0, 38))]}),
            ("blocked start", lambda a: {**a, "start": [0, 1]}),
            ("unknown argument", lambda a: {**a, str(rng.choice(["avoid", "deadline", "budget", "max_fuel"])): 1})]
    seeds = [a for _, a in base] or [{}]
    for i in range(n_mut):
        name, fn = muts[i % len(muts)]
        base.append((name, fn(dict(seeds[int(rng.integers(len(seeds)))]))))
    checker = DispatcherTools(world, validate=True)
    rows = {}
    for kind, args in base:
        ok, _n, _e = checker.validate("plan_route", args)
        naive = DispatcherTools(world, validate=False).call("plan_route", args)
        val = DispatcherTools(world, validate=True).call("plan_route", args)
        if ok:
            same = (naive.get("found") == val.get("found") and naive.get("cost") == val.get("cost")
                    and naive.get("delivery_order") == val.get("delivery_order"))
            n_out = "executed correctly" if same else "SILENT WRONG PLAN"
            v_out = "executed correctly" if "error" not in val else "false rejection"
        else:
            if "error" in naive:
                n_out = "raw exception" if "VALIDATION" not in naive["error"] else "rejected"
            elif naive.get("found"):
                n_out = "SILENT WRONG PLAN"
            else:
                n_out = "misleading 'no route'"
            v_out = "rejected with reason" if "VALIDATION" in str(val.get("error", "")) else "executed"
        key = kind if kind == "LLM-generated" else "injected: " + kind
        r = rows.setdefault(key, {"cases": 0})
        r["cases"] += 1
        for tag, out in (("naive", n_out), ("validated", v_out)):
            r[f"{tag}: {out}"] = r.get(f"{tag}: {out}", 0) + 1
    df = pd.DataFrame([{"argument source": k, **v} for k, v in rows.items()]).fillna(0)
    cols = ["argument source", "cases"] + sorted(c for c in df.columns if c.startswith("naive")) +         sorted(c for c in df.columns if c.startswith("validated"))
    df = df[cols]
    for c in cols[1:]:
        df[c] = df[c].astype(int)
    tot = df[cols[1:]].sum()
    df.loc[len(df)] = ["TOTAL", *[int(x) for x in tot.values]]
    save_table(df, "D4_validation_fault_injection",
               "Part D: what the validation layer prevents - LLM arguments + seeded hallucination injections")
    return df


def analyse(world, models):
    header("PART D - LLM dispatcher (local Ollama model)")
    cache = load_cache()
    sig = world_signature(world)
    reqs = make_requests(world)
    direct = {r["id"]: direct_planner(world, r) for r in reqs}
    rows, err_rows, summ = [], [], []
    configs = []
    for model in models:
        for mode, _ in MODES:
            if any(k.startswith(f"{sig}|{model}|{mode}|") for k in cache["runs"]):
                configs.append((model, mode))
    if not configs:
        log("No cached LLM runs for this instance. Run: python -m experiments.partD_llm --collect")
        return None
    scored = {}
    for model, mode in configs:
        for r in reqs:
            run = cache["runs"].get(f"{sig}|{model}|{mode}|{r['id']}")
            if run is None:
                continue
            sc = score_run(world, r, _tools_from_cache(run), run["final"], len(run["calls"]))
            sc["seconds"] = run["seconds"]
            scored[(model, mode, r["id"])] = sc
            for cat, items in sc["errors"].items():
                for it in items:
                    err_rows.append({"model": model, "mode": mode, "req": r["id"], "category": cat,
                                     "detail": it[:110]})
            if not sc["success"] and sc["violations"]:
                err_rows.append({"model": model, "mode": mode, "req": r["id"], "category": "plan_violation",
                                 "detail": "; ".join(sc["violations"])[:110]})
    # ---- per-request table (main model)
    main = models[0]
    for r in reqs:
        row = {"req": r["id"], "diff": r["difficulty"], "type": r["expect"],
               "request": r["text"][:58] + ("..." if len(r["text"]) > 58 else "")}
        for model, mode in configs:
            if model != main:
                continue
            sc = scored.get((model, mode, r["id"]))
            row[f"{mode}"] = ("✓" if sc["success"] else "✗") if sc else "-"
            row[f"calls_{mode}"] = sc["tool_calls"] if sc else None
        row["direct"] = "✓" if direct[r["id"]]["success"] else "✗"
        sc = scored.get((main, "validated", r["id"]))
        row["cost_llm"] = sc["cost"] if sc and sc["cost"] is not None else "-"
        row["cost_direct"] = direct[r["id"]]["cost"] if direct[r["id"]]["cost"] is not None else "-"
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df, "D1_requests", f"Part D: 20 dispatcher requests, {main} (validated vs naive) vs direct planner")
    # ---- summary
    for model, mode in configs:
        scs = [scored[(model, mode, r["id"])] for r in reqs if (model, mode, r["id"]) in scored]
        k = sum(s["success"] for s in scs)
        plan_ids = [r["id"] for r in reqs if r["expect"] == "plan"]
        gaps = []
        for rid in plan_ids:
            s = scored.get((model, mode, rid))
            if s and s["success"] and s["cost"] is not None and direct[rid]["cost"]:
                gaps.append(100 * (s["cost"] - direct[rid]["cost"]) / direct[rid]["cost"])
        summ.append({"agent": f"LLM {model} ({mode})", "success": fmt_rate(k, len(scs)),
                     "succ_n": f"{k}/{len(scs)}",
                     "mean_tool_calls": round(sum(s["tool_calls"] for s in scs) / len(scs), 2),
                     "cost_gap_%": round(sum(gaps) / len(gaps), 2) if gaps else 0.0,
                     "wrong_tool": sum(len(s["errors"]["wrong_tool"]) for s in scs),
                     "invented_args": sum(len(s["errors"]["invented_args"]) for s in scs),
                     "ignored_constr": sum(len(s["errors"]["ignored_constraint"]) for s in scs),
                     "mean_s": round(sum(s["seconds"] for s in scs) / len(scs), 1)})
    k = sum(d["success"] for d in direct.values())
    summ.append({"agent": "Direct planner (ground-truth args)", "success": fmt_rate(k, len(reqs)),
                 "succ_n": f"{k}/{len(reqs)}",
                 "mean_tool_calls": round(sum(d["tool_calls"] for d in direct.values()) / len(reqs), 2),
                 "cost_gap_%": 0.0, "wrong_tool": 0, "invented_args": 0, "ignored_constr": 0, "mean_s": 0.0})
    sdf = pd.DataFrame(summ)
    save_table(sdf, "D2_summary", "Part D: LLM dispatcher vs direct planner (success with 95% Wilson CI)")
    edf = pd.DataFrame(err_rows) if err_rows else pd.DataFrame(columns=["model", "mode", "req", "category", "detail"])
    save_table(edf, "D3_error_log", "Part D: every wrong tool / invented argument / ignored constraint")
    # ---- figure: success by difficulty
    fig, ax = plt.subplots(figsize=(7, 3.6))
    diffs = sorted({r["difficulty"] for r in reqs})
    width = 0.8 / (len(configs) + 1)
    for j, (model, mode) in enumerate(configs + [("direct", "")]):
        ys = []
        for d in diffs:
            ids_ = [r["id"] for r in reqs if r["difficulty"] == d]
            if model == "direct":
                ys.append(100 * sum(direct[i]["success"] for i in ids_) / len(ids_))
            else:
                ys.append(100 * sum(scored[(model, mode, i)]["success"] for i in ids_
                                    if (model, mode, i) in scored) / len(ids_))
        ax.bar([d + (j - len(configs) / 2) * width for d in diffs], ys, width,
               label="direct planner" if model == "direct" else f"{model} {mode}")
    ax.set_xlabel("request difficulty level"); ax.set_ylabel("success rate (%)")
    ax.set_xticks(diffs); ax.set_ylim(0, 105); ax.legend(fontsize=7, ncol=2)
    save_fig(fig, "D_success_by_difficulty", "LLM dispatcher success by difficulty")
    # ---- traces
    tdir = os.path.join(RESULTS_DIR, "traces")
    os.makedirs(tdir, exist_ok=True)
    for rid in (5, 14, 19):
        for mode in ("validated", "naive"):
            run = cache["runs"].get(f"{sig}|{main}|{mode}|{rid}")
            if not run:
                continue
            txt = (f"{stamp()}\nRequest {rid} ({mode}, {main}): {reqs[rid - 1]['text']}\n\n"
                   + format_trace(run["trace"], run["final"]))
            with open(os.path.join(tdir, f"trace_req{rid}_{mode}.txt"), "w", encoding="utf-8") as f:
                f.write(txt)
    d4 = fault_injection(world, cache, sig)
    save_json({"summary": summ, "per_request": rows, "fault_injection": d4.to_dict("records")}, "partD_summary")
    return sdf


def main():
    p = add_cli_args(argparse.ArgumentParser())
    p.add_argument("--collect", action="store_true")
    p.add_argument("--rerun", action="store_true")
    args = p.parse_args()
    s = settings_from_args(args)
    world = build_world(s)
    models = [s.llm_model, s.llm_compare_model]
    if args.collect:
        collect(world, models, rerun=args.rerun, url=s.llm_url)
    analyse(world, models)


if __name__ == "__main__":
    main()
