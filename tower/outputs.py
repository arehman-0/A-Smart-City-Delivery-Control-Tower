"""Stamped outputs for the project (results_project/): every table, figure and log line
carries the full names and CMS IDs of the group (same helpers as the OEL, other folder)."""
from __future__ import annotations

import json
import os

from config import stamp
from src.outputs import _has_tabulate, _json_default, df_to_latex
from tower.pconfig import PROJECT_RESULTS

FIG_DIR = os.path.join(PROJECT_RESULTS, "figures")
TAB_DIR = os.path.join(PROJECT_RESULTS, "tables")
LOG_DIR = os.path.join(PROJECT_RESULTS, "logs")
for d in (PROJECT_RESULTS, FIG_DIR, TAB_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)


def log(msg: str = ""):
    print(f"[{stamp()}] {msg}", flush=True)


def header(title: str):
    line = "=" * 100
    print(f"\n{line}\n{title}\n{stamp()}\n{line}", flush=True)


def save_table(df, name: str, caption: str = "", floatfmt=3):
    with open(os.path.join(TAB_DIR, f"{name}.csv"), "w", encoding="utf-8", newline="") as f:
        f.write(f"# {stamp()}\n")
        if caption:
            f.write(f"# {caption}\n")
        df.to_csv(f, index=False)
    with open(os.path.join(TAB_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n_{stamp()}_\n\n")
        f.write(df.to_markdown(index=False, floatfmt=f".{floatfmt}f") if _has_tabulate()
                else df.to_string(index=False))
        f.write("\n")
    with open(os.path.join(TAB_DIR, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write(df_to_latex(df, floatfmt))
    print(f"\n[{name}] {caption}\n{stamp()}\n{df.to_string(index=False)}\n", flush=True)


def save_fig(fig, name: str, title: str | None = None):
    import matplotlib.pyplot as plt
    if title:
        fig.suptitle(title, fontsize=11)
    w_in, h_in = fig.get_size_inches()
    text = stamp()
    if w_in < 6:
        parts = text.split(" | ")
        text = " | ".join(parts[:2]) + "\n" + " | ".join(parts[2:])
    fig.text(0.5, 0.004, text, ha="center", va="bottom", fontsize=6.0, color="#444", linespacing=1.15)
    bottom = (0.035 if w_in >= 6 else 0.26 / h_in * 1.0)
    fig.tight_layout(rect=(0, max(bottom, 0.035), 1, 0.96 if title else 1))
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(path, dpi=160)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    plt.close(fig)
    print(f"[figure] {path}  |  {stamp()}", flush=True)
    return path


def save_json(obj, name: str):
    path = os.path.join(PROJECT_RESULTS, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp(), **obj} if isinstance(obj, dict) else {"stamp": stamp(), "data": obj},
                  f, indent=2, default=_json_default)
    return path


def save_text(text: str, name: str):
    path = os.path.join(LOG_DIR, f"{name}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(stamp() + "\n" + "=" * 100 + "\n" + text + "\n" + "=" * 100 + "\n" + stamp() + "\n")
    return path
