"""Task 4 - The LLM dispatcher agent (local Ollama model, no cloud API).

Our own ReAct loop on top of Ollama's native tool calling (the HTTP client is reused from the
OEL: src/llm_agent.py).  Thought -> Action (tool call) -> Observation (tool result), until
the model answers in plain text.  Every tool call goes through DispatcherTools.call, which
VALIDATES the arguments before anything is executed.  Runs are cached in
results_project/llm_cache.json so run_all.py reproduces the tables without a GPU.
"""
from __future__ import annotations

import json
import os
import time

from src.llm_agent import ollama_available, ollama_chat  # noqa: F401 (re-exported)
from tower.dispatcher import TOOL_SCHEMAS, DispatcherTools, world_signature
from tower.pconfig import PROJECT_RESULTS

CACHE = os.path.join(PROJECT_RESULTS, "llm_cache.json")

SYSTEM_PROMPT = """You are the dispatcher of a smart-city delivery company (the control tower).
The city has a depot, 6 named delivery stops (ids 1..6), {F} vans (ids 0..{F1}), {H} time slots
per day (0..{H1}) and 5 corridors: north, south, east, west, centre. Rush hour slots: {RUSH}.
You act ONLY through the tools:
- plan_route: routes through delivery stops (put every stop the user names in 'stops'; stops the
  user wants first go in 'first' in order; use risk_aware=true when the user wants to avoid risk).
- simulate: run a whole day (C0 = OEL planner only, C1 = + CSP schedule, C2 = + risk-aware costs).
- reschedule: re-solve the schedule after a disruption (vehicle_breakdown target = van id,
  depot_outage target = number of slots, rush_parcel target = number of parcels).
- query_risk: delay probability of a corridor (or of a stop's corridor) in a slot.
Never invent stop ids, van ids, slots or corridors. If the user mentions something that does not
exist, do not call a tool with it: say clearly that it does not exist.
Answer briefly with the numbers the tools returned."""


def system_prompt(tower):
    from tower.risk import rush_slots
    P = tower.project
    return SYSTEM_PROMPT.format(F=P.fleet_size, F1=P.fleet_size - 1, H=P.horizon, H1=P.horizon - 1,
                                RUSH=sorted(rush_slots(P.horizon)))


def run_request(tower, text, model, url="http://localhost:11434", validate=True, max_turns=6,
                think=True, seed=7):
    tools = DispatcherTools(tower, validate=validate)
    messages = [{"role": "system", "content": system_prompt(tower)},
                {"role": "user", "content": text}]
    trace, final = [], ""
    t_start = time.perf_counter()
    for turn in range(max_turns):
        t0 = time.perf_counter()
        try:
            resp = ollama_chat(url, model, messages, TOOL_SCHEMAS, think=think, seed=seed)
        except Exception as e:
            trace.append({"turn": turn, "error": f"LLM call failed: {e}"})
            final = f"[LLM error: {e}]"
            break
        msg = resp.get("message", {})
        thought = (msg.get("thinking") or "").strip()
        content = (msg.get("content") or "").strip()
        calls = msg.get("tool_calls") or []
        step = {"turn": turn, "thought": thought[:1500], "content": content,
                "llm_seconds": round(time.perf_counter() - t0, 2), "actions": []}
        if not calls:
            final = content
            step["final"] = True
            trace.append(step)
            break
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        for c in calls:
            fn = c.get("function", {})
            name = fn.get("name")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"_unparseable": args}
            obs = tools.call(name, args)
            step["actions"].append({"tool": name, "args": args, "observation": obs})
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(obs, default=str)[:4000]})
        trace.append(step)
    else:
        final = final or "[stopped: max turns reached]"
    return final, trace, tools, time.perf_counter() - t_start


def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {"runs": {}}


def save_cache(cache):
    from config import stamp
    os.makedirs(PROJECT_RESULTS, exist_ok=True)
    cache["stamp"] = stamp()
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1, default=str)


def cache_key(tower, model, req_id, validate):
    return f"{world_signature(tower)}|{model}|{req_id}|{'val' if validate else 'naive'}"


def replay(tower, entry, validate=True):
    """Re-execute the cached tool calls of an LLM run through the validator (so the scoring
    and the tool outputs are recomputed from the current code, not trusted from the cache)."""
    tools = DispatcherTools(tower, validate=validate)
    for st in entry["trace"]:
        for a in st.get("actions", []):
            tools.call(a["tool"], a["args"])
    return tools


def format_trace(trace, final) -> str:
    lines = []
    for st in trace:
        if st.get("error"):
            lines.append(f"[error] {st['error']}")
            continue
        if st.get("thought"):
            lines.append(f"Thought [REASON]: {st['thought'][:500]}")
        for a in st.get("actions", []):
            lines.append(f"Action  [ACT]   : {a['tool']}({json.dumps(a['args'])})")
            lines.append(f"Observation [SENSE]: {json.dumps(a['observation'], default=str)[:500]}")
    lines.append(f"Final answer: {final}")
    return "\n".join(lines)
