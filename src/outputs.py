"""Stamped outputs: every table, figure and log line carries the names + CMS IDs."""
from __future__ import annotations

import json
import math
import os

import numpy as np

from config import RESULTS_DIR, stamp

os.makedirs(RESULTS_DIR, exist_ok=True)
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)


def log(msg: str = ""):
    print(f"[{stamp()}] {msg}", flush=True)


def header(title: str):
    line = "=" * 100
    print(f"\n{line}\n{title}\n{stamp()}\n{line}", flush=True)


def save_table(df, name: str, caption: str = "", floatfmt=3):
    """CSV (stamp as first comment line), Markdown and a LaTeX tabular for the report."""
    csv_path = os.path.join(TAB_DIR, f"{name}.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        f.write(f"# {stamp()}\n")
        if caption:
            f.write(f"# {caption}\n")
        df.to_csv(f, index=False)
    with open(os.path.join(TAB_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write(f"**{caption}**\n\n_{stamp()}_\n\n")
        f.write(df.to_markdown(index=False, floatfmt=f".{floatfmt}f") if _has_tabulate()
                else df.to_string(index=False))
        f.write("\n")
    tex = df_to_latex(df, floatfmt)
    with open(os.path.join(TAB_DIR, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"\n[{name}] {caption}\n{stamp()}\n{df.to_string(index=False)}\n", flush=True)
    return csv_path


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except Exception:
        return False


def _tex_escape(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"),
                 ("^", r"\^{}"), ("±", r"$\pm$"), ("≤", r"$\le$"), ("→", r"$\rightarrow$"),
                 ("−", "-"), ("×", r"$\times$"), ("∞", r"$\infty$")]:
        s = s.replace(a, b)
    return s


def _fmt(v, floatfmt):
    if isinstance(v, (float, np.floating)):
        if math.isinf(v):
            return "inf"
        if math.isnan(v):
            return "--"
        if abs(v) >= 1000 and float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:.{floatfmt}f}" if not float(v).is_integer() else f"{int(v)}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}" if abs(int(v)) >= 10000 else str(int(v))
    return str(v)


def df_to_latex(df, floatfmt=3):
    cols = list(df.columns)
    out = [r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", r"\toprule",
           " & ".join(_tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        out.append(" & ".join(_tex_escape(_fmt(v, floatfmt)) for v in row.values) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def save_fig(fig, name: str, title: str | None = None):
    """Adds the stamp to the bottom of every figure, saves PNG (and PDF for LaTeX)."""
    if title:
        fig.suptitle(title, fontsize=11)
    w_in, h_in = fig.get_size_inches()
    text = stamp()
    if w_in < 6:   # narrow (column-width) figure: stamp on two lines so it is never cut off
        parts = text.split(" | ")
        text = " | ".join(parts[:2]) + "\n" + " | ".join(parts[2:])
    fig.text(0.5, 0.004, text, ha="center", va="bottom", fontsize=6.0, color="#444", linespacing=1.15)
    bottom = (0.03 if w_in >= 6 else 0.26) * (1 if w_in >= 6 else 1 / h_in)
    fig.tight_layout(rect=(0, max(bottom, 0.03), 1, 0.97 if title else 1))
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(path, dpi=160)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"))
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"[figure] {path}  |  {stamp()}", flush=True)
    return path


def save_json(obj, name: str):
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp(), **obj} if isinstance(obj, dict) else {"stamp": stamp(), "data": obj},
                  f, indent=2, default=_json_default)
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)
