"""Matplotlib rendering of the city: terrain, obstacles, one-way arrows, tunnels, stops,
route and rival.  Shared by the report figures and the Streamlit UI."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from config import stamp
from src.world import DIRS

TERRAIN_COLORS = ["#d9d9d9", "#b7e1a1", "#b08d57", "#7fb3e6"]   # road, grass, mud, ford
BLOCK_COLOR = "#2b2b2b"
TUNNEL_COLORS = ["#e41a1c", "#984ea3", "#ff7f00", "#a65628", "#f781bf"]


def draw_world(world, ax=None, route=None, rival=None, agent=None, title=None, trail=None,
               show_oneway=True, show_stamp=True, route_color="#d62728", rival_trail=None,
               delivered=()):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 7.4))
    n = world.n
    img = np.where(world.grid >= 0, world.grid, 4)
    cmap = ListedColormap(TERRAIN_COLORS + [BLOCK_COLOR])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
    # one-way arrows
    if show_oneway:
        rs, cs = np.nonzero(world.oneway >= 0)
        for r, c in zip(rs, cs):
            dr, dc = DIRS[int(world.oneway[r, c])]
            ax.annotate("", xy=(c + 0.38 * dc, r + 0.38 * dr), xytext=(c - 0.38 * dc, r - 0.38 * dr),
                        arrowprops=dict(arrowstyle="-|>", color="#1f3b73", lw=0.9, mutation_scale=7))
    # tunnels
    for k, (a, b) in enumerate(world.tunnels):
        col = TUNNEL_COLORS[k % len(TUNNEL_COLORS)]
        ax.plot([a[1], b[1]], [a[0], b[0]], ls=":", color=col, lw=1.0, alpha=0.8)
        for m in (a, b):
            ax.scatter(m[1], m[0], marker="o", s=70, facecolors="none", edgecolors=col, linewidths=2)
            ax.text(m[1] + 0.45, m[0] - 0.45, f"T{k + 1}", color=col, fontsize=7, weight="bold")
    # route
    if route:
        segs = [[]]
        for i, cell in enumerate(route):
            if i > 0 and abs(cell[0] - route[i - 1][0]) + abs(cell[1] - route[i - 1][1]) > 1:
                segs.append([])          # teleport: break the line
            segs[-1].append(cell)
        for sg in segs:
            if len(sg) > 1:
                ax.plot([c[1] for c in sg], [c[0] for c in sg], color=route_color, lw=2.0, alpha=0.85)
    if trail:
        ax.plot([c[1] for c in trail], [c[0] for c in trail], color="#1b9e77", lw=1.6, alpha=0.9)
    if rival_trail:
        ax.plot([c[1] for c in rival_trail], [c[0] for c in rival_trail], color="black", lw=1.0,
                ls="--", alpha=0.6)
    # depot and stops
    d = world.depot
    ax.scatter(d[1], d[0], marker="s", s=150, c="#ffd700", edgecolors="black", zorder=5)
    ax.text(d[1] + 0.5, d[0] + 0.9, "DEPOT", fontsize=7, weight="bold")
    for i, s in enumerate(world.stops):
        done = (i + 1) in delivered
        ax.scatter(s[1], s[0], marker="*", s=230, c="#7f7f7f" if done else "#ff1493",
                   edgecolors="black", zorder=5)
        ax.text(s[1] + 0.5, s[0] - 0.5, str(i + 1), fontsize=9, weight="bold", color="black", zorder=6)
    if agent is not None:
        ax.scatter(agent[1], agent[0], marker="o", s=140, c="#1b9e77", edgecolors="white", zorder=7)
    if rival is not None:
        ax.scatter(rival[1], rival[0], marker="X", s=170, c="black", edgecolors="red", zorder=7)
    ax.set_xticks(range(0, n, 5)); ax.set_yticks(range(0, n, 5))
    ax.tick_params(labelsize=7)
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    handles = [Patch(color=TERRAIN_COLORS[i], label=f"{t} ({int(world.cost_lut[i])})")
               for i, t in enumerate(["road", "grass", "mud", "ford"])]
    handles.append(Patch(color=BLOCK_COLOR, label="blocked"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5, fontsize=7,
              frameon=False)
    if title:
        ax.set_title(title, fontsize=10)
    if show_stamp:
        ax.figure.text(0.5, 0.005, stamp(), ha="center", va="bottom", fontsize=6.5, color="#333")
    return ax
