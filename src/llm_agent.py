"""Part D - LLM dispatcher agent (local model through Ollama, no cloud API).

A ReAct-style loop written by us on top of Ollama's native tool calling:

    Thought      <- the model's reasoning ("thinking" channel / content)   [REASON]
    Action       <- a tool call chosen by the model                        [ACT]
    Observation  <- the JSON the tool returned                              [SENSE]

Every step is recorded so the trace can be printed and mapped to Lab 3's
Sense-Reason-Act cycle.  Temperature 0 + fixed seed make runs repeatable; results are
cached to JSON so `run_all.py` reproduces the tables without re-querying the model.
"""
from __future__ import annotations

import json
import time
import urllib.request

from src.dispatcher import TOOL_SCHEMAS, DispatcherTools

SYSTEM_PROMPT = """You are the dispatcher of an autonomous delivery van in a grid city.
You control the van ONLY through the provided tools. Rules:
- Use get_instance_info when you need to know the stops, terrain or depot.
- Use plan_route to plan; pass every constraint the user states as tool arguments.
- Use simulate only after a plan exists and only if the user asks to run/simulate it.
- Use query_tunnels / check_one_way for questions about tunnels or one-way streets.
- Never invent stop ids, cells or arguments. If a request is impossible or invalid, say so clearly.
- Traffic rules (one-way streets) can never be ignored.
Finish with a short answer that states the result (cost, delivery order, or the reason it is impossible)."""


def ollama_chat(url, model, messages, tools, think=True, seed=7, timeout=900, retries=3):
    """POST /api/chat; transient server errors (HTTP 500, model reload) are retried."""
    last = None
    for attempt in range(retries):
        try:
            return _ollama_chat_once(url, model, messages, tools, think, seed, timeout)
        except Exception as e:  # infrastructure failure, not a model decision
            last = e
            time.sleep(3 * (attempt + 1))
    raise last


def _ollama_chat_once(url, model, messages, tools, think, seed, timeout):
    body = {"model": model, "messages": messages, "tools": tools, "stream": False,
            "think": think, "options": {"temperature": 0, "seed": seed, "num_ctx": 8192}}
    req = urllib.request.Request(f"{url}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_available(url="http://localhost:11434", model=None) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as r:
            tags = json.loads(r.read())
        return model is None or any(m["name"] == model for m in tags.get("models", []))
    except Exception:
        return False


def run_dispatcher(world, request_text, model, url="http://localhost:11434", validate=True,
                   max_turns=8, think=True, seed=7):
    """Run one natural-language request. Returns (final_text, trace, tools)."""
    tools = DispatcherTools(world, validate=validate)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": request_text}]
    trace = []
    final = ""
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
        step = {"turn": turn, "thought": thought, "content": content,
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
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(obs, default=str)})
        trace.append(step)
    else:
        final = final or "[stopped: max turns reached]"
    return final, trace, tools, time.perf_counter() - t_start


def format_trace(trace, final) -> str:
    """Thought / Action / Observation text with the Sense-Reason-Act mapping."""
    lines = []
    for st in trace:
        if st.get("error"):
            lines.append(f"[error] {st['error']}")
            continue
        if st.get("thought"):
            lines.append(f"Thought [REASON]: {st['thought'][:600]}")
        for a in st.get("actions", []):
            lines.append(f"Action  [ACT]   : {a['tool']}({json.dumps(a['args'])})")
            lines.append(f"Observation [SENSE]: {json.dumps(a['observation'], default=str)[:600]}")
    lines.append(f"Final answer: {final}")
    return "\n".join(lines)
