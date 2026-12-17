"""OEL animation scenes: delivery tour vs chaser, search algorithms exploring, game-tree search."""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np
import pygame

from animation.engine import (ACCENT, BAD, BG, FG, GOOD, MAP_BOX, MUTED, PANEL, PANEL_X, W, WARN,
                              GridView, Scene, bar, lerp, lerp_cell, text)
from config import RESULTS_DIR, Settings
from src.game import AgentEval, EvalWeights, GameSearch
from src.heuristics import HeuristicFactory
from src.problem import DeliveryProblem, popcount
from src.search import astar, bfs, ucs
from src.simulate import Simulator
from src.world import build_world

STOP_COL = (255, 20, 147)
DONE_COL = (120, 120, 120)


def tuned_weights():
    p = os.path.join(RESULTS_DIR, "partC_summary.json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f).get("tuned_weights")
        return EvalWeights(**{k: v for k, v in d.items() if k in EvalWeights.__dataclass_fields__})
    except Exception:
        return EvalWeights()


def panel_box(screen, y, h, title=None):
    r = pygame.Rect(PANEL_X, y, W - PANEL_X - 16, h)
    pygame.draw.rect(screen, PANEL, r, border_radius=10)
    if title:
        text(screen, title, (r.x + 14, r.y + 10), 17, ACCENT, True)
    return r


# =============================================================================== 1. tour
class TourScene(Scene):
    """The single van's full delivery tour (6 stops, reload at the depot, C = 3) against the
    chaser: planned A* route, slips, replanning, and Alpha-Beta evasion inside a 9x9 window."""
    title = "Delivery tour vs chaser"
    fps_base = 6.0
    POLICIES = ["alphabeta", "minimax", "planner"]

    def __init__(self):
        self.policy = "alphabeta"
        self.slip = None
        self.view = None

    def keys(self):
        return [("A", f"change policy (now: {self.policy})"),
                ("[ / ]", "slip probability - / +"),
                ("", "pink star = stop to deliver, grey = delivered; blue ring = Alpha-Beta in control")]

    def on_key(self, key):
        if key == pygame.K_a:
            i = self.POLICIES.index(self.policy)
            self.policy = self.POLICIES[(i + 1) % len(self.POLICIES)]
            return True
        if key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
            base = self.slip if self.slip is not None else self.world.slip
            self.slip = round(min(0.6, max(0.0, base + (0.05 if key == pygame.K_RIGHTBRACKET else -0.05))), 2)
            return True
        return False

    def prepare(self, seed):
        s = Settings()
        s.slip_probability = self.slip
        self.world = build_world(s)
        if self.view is None or self.view.w.n != self.world.n:
            self.view = GridView(self.world)
            self.view.build()
        self.view.w = self.world
        sim = Simulator(self.world, weights=tuned_weights(), policy=self.policy, seed=seed, record=True)
        res = sim.run()
        w = self.world
        first_plan = res.trace[0].get("plan", []) if res.trace else []
        start = {"agent": w.depot, "rival": sim.rival_home, "mask": 0,
                 "load": sim.initial[2], "slipped": False, "engaged": False, "cost": 0.0,
                 "nodes": 0, "plan": [w.depot] + first_plan}
        self.frames = [start] + res.trace
        self.res = res
        self.C = w.capacity
        # running counters per frame
        self.cum = []
        slips = rep = eng = nodes = 0
        for fr in self.frames:
            slips += fr.get("slipped", False)
            rep += fr.get("replan", False)
            eng += fr.get("engaged", False)
            nodes += fr.get("nodes", 0)
            self.cum.append((slips, rep, eng, nodes))

    def length(self):
        return len(self.frames)

    def draw(self, screen, t):
        w, v = self.world, self.view
        i = int(t)
        f = t - i
        a = self.frames[i]
        b = self.frames[min(i + 1, len(self.frames) - 1)]
        v.draw_base(screen)
        # trail
        trail = [fr["agent"] for fr in self.frames[:i + 1]]
        v.path(screen, trail, (40, 170, 90), 3)
        # planned route
        plan = a.get("plan") or []
        v.path(screen, [a["agent"]] + plan, (230, 50, 50), 2)
        v.depot(screen, w.depot)
        for k, s in enumerate(w.stops):
            done = (a["mask"] >> k) & 1
            v.star(screen, s, DONE_COL if done else STOP_COL, str(k + 1))
        van = lerp_cell(a["agent"], b["agent"], f)
        riv = lerp_cell(a["rival"], b["rival"], f)
        engaged = b.get("engaged") and i + 1 < len(self.frames)
        if engaged:
            half = w.settings.game_window // 2
            c = a["agent"]
            r0, c0 = max(0, c[0] - half), max(0, c[1] - half)
            r1, c1 = min(w.n - 1, c[0] + half), min(w.n - 1, c[1] + half)
            tl = v.rect((r0, c0)).topleft
            br = v.rect((r1, c1)).bottomright
            pygame.draw.rect(screen, (86, 156, 255), (tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]), 3)
        v.rival(screen, riv)
        x, y = v.agent(screen, van, (40, 190, 110), str(a["load"]), ring=ACCENT if engaged else None)
        if b.get("slipped") and i + 1 < len(self.frames):
            text(screen, "SLIP!", (x, y - 26), 18, WARN, True, "center")
        self._panel(screen, i)

    def _panel(self, screen, i):
        w = self.world
        fr = self.frames[i]
        slips, rep, eng, nodes = self.cum[i]
        r = panel_box(screen, 64, 360, "OEL - one van, 6 stops, capacity 3, a chaser of depth 3")
        y = r.y + 44
        pol = {"alphabeta": "Alpha-Beta (our ordering)", "minimax": "Minimax", "planner": "A* plan only"}
        rows = [("policy", pol[self.policy]), ("slip probability", f"{w.slip:g}"),
                ("step", f"{i} / {len(self.frames) - 1}"), ("cost so far", f"{fr['cost']:.0f}"),
                ("slips", slips), ("replans", rep), ("moves decided by game search", eng),
                ("game-tree nodes searched", f"{nodes:,}")]
        for k, val in rows:
            text(screen, k, (r.x + 16, y), 16, MUTED)
            text(screen, val, (r.right - 16, y), 16, FG, True, "topright")
            y += 26
        delivered = popcount(fr["mask"])
        text(screen, "delivered", (r.x + 16, y + 4), 16, MUTED)
        bar(screen, (r.x + 150, y + 8, r.width - 230, 12), delivered / len(w.stops), GOOD)
        text(screen, f"{delivered}/{len(w.stops)}", (r.right - 16, y + 4), 16, FG, True, "topright")
        y += 30
        text(screen, "load in the van", (r.x + 16, y + 4), 16, MUTED)
        for k in range(self.C):
            col = (255, 200, 60) if k < fr["load"] else (60, 66, 80)
            pygame.draw.rect(screen, col, (r.x + 150 + k * 30, y + 4, 24, 20), border_radius=4)
        # step explanation
        r2 = panel_box(screen, 436, 220, "What is happening")
        nxt = self.frames[min(i + 1, len(self.frames) - 1)]
        lines = []
        if nxt.get("engaged"):
            lines.append(f"Chaser within reach: the van switched to {pol[self.policy].split(' (')[0]}")
            lines.append(f"on the 9x9 window (blue box): {nxt.get('nodes', 0):,} nodes this move.")
        else:
            lines.append("The chaser is far away: the van follows its A* route (red).")
        if nxt.get("slipped"):
            lines.append("The move SLIPPED sideways -> the van replans from where it is.")
        if nxt.get("load", 0) > fr["load"]:
            lines.append("Back at the depot: reloaded (van capacity is our third twist).")
        if popcount(nxt["mask"]) > popcount(fr["mask"]):
            lines.append("Parcel delivered!")
        for k, ln in enumerate(lines):
            text(screen, ln, (r2.x + 16, r2.y + 44 + 24 * k), 15, FG)
        if i == len(self.frames) - 1:
            out = self.res.outcome.upper()
            col = GOOD if out == "WIN" else (BAD if out == "LOSS" else WARN)
            rr = panel_box(screen, 668, 150)
            text(screen, out, (rr.centerx, rr.y + 50), 48, col, True, "center")
            msg = {"WIN": "all 6 parcels delivered", "LOSS": "intercepted by the chaser",
                   "DRAW": "step limit reached"}.get(out, "")
            text(screen, msg, (rr.centerx, rr.y + 105), 18, FG, False, "center")
        else:
            rr = panel_box(screen, 668, 150, "Legend")
            text(screen, "green dot = our van (number = parcels on board)", (rr.x + 16, rr.y + 44), 15, FG)
            text(screen, "red X = the chaser    yellow D = depot", (rr.x + 16, rr.y + 68), 15, FG)
            text(screen, "green line = path driven, red line = current plan", (rr.x + 16, rr.y + 92), 15, FG)
            text(screen, "circles + dashes = teleport tunnels, arrows = one-way", (rr.x + 16, rr.y + 116), 15, FG)


# =============================================================================== 2. search
class SearchScene(Scene):
    """BFS, UCS and A* (h_TDM) expanding nodes side by side at the same rate."""
    title = "Search algorithms exploring"
    fps_base = 30.0
    BOXES = [pygame.Rect(16, 96, 460, 460), pygame.Rect(490, 96, 460, 460), pygame.Rect(964, 96, 460, 460)]
    COLS = [(120, 170, 255), (255, 170, 60), (90, 220, 140)]

    def __init__(self):
        self.stop = 3          # 0-based stop index (stop 4)
        self.full = False
        self.views = None

    def keys(self):
        return [("S", "next goal stop (single leg mode)"),
                ("F", f"toggle full tour mode (6 stops, C = 3)   now: {'full' if self.full else 'single leg'}"),
                ("", "all three algorithms expand at the SAME speed - A* finishes first")]

    def on_key(self, key):
        if key == pygame.K_s:
            self.stop = (self.stop + 1) % 6
            self.full = False
            return True
        if key == pygame.K_f:
            self.full = not self.full
            return True
        return False

    def prepare(self, seed):
        world = build_world(Settings())
        self.world = world
        if self.views is None:
            self.views = [GridView(world, b) for b in self.BOXES]
            for v in self.views:
                v.build(show_oneway=False)
        prob = DeliveryProblem(world) if self.full else DeliveryProblem(world, subset=[self.stop])
        hf = HeuristicFactory(prob)
        self.runs = []
        for name, fn in [("BFS", lambda tr: bfs(prob, trace=tr)),
                         ("UCS", lambda tr: ucs(prob, trace=tr)),
                         ("A* (h_TDM)", lambda tr: astar(prob, hf.make("tdm"), trace=tr))]:
            tr = []
            r = fn(tr)
            cells = [world.cell(s[0]) for s in tr]
            path = prob.path_cells(r.states) if r.found else []
            self.runs.append({"name": name, "cells": cells, "path": path, "res": r})
        longest = max(len(x["cells"]) for x in self.runs)
        self.rate = max(1.0, longest / 420.0)              # expansions per frame (same for all)
        self.n_frames = int(math.ceil(longest / self.rate)) + 40
        self.cache = [None, None, None]

    def length(self):
        return self.n_frames

    def _layer(self, k, upto):
        """Incrementally painted expansion layer (heat by how often a cell was expanded)."""
        run = self.runs[k]
        c = self.cache[k]
        if c is None or c["upto"] > upto:
            v = self.views[k]
            surf = pygame.Surface(v.box.size, pygame.SRCALPHA)
            c = {"surf": surf, "upto": 0, "count": {}}
            self.cache[k] = c
        v = self.views[k]
        col = self.COLS[k]
        for cell in run["cells"][c["upto"]:upto]:
            n = c["count"].get(cell, 0) + 1
            c["count"][cell] = n
            a = min(220, 70 + 30 * math.log2(n + 1))
            rr = v.rect(cell).move(-v.box.x, -v.box.y)
            c["surf"].fill((0, 0, 0, 0), rr)
            c["surf"].fill((*col, int(a)), rr)
        c["upto"] = upto
        return c["surf"]

    def draw(self, screen, t):
        w = self.world
        mode = "full tour: depot -> all 6 stops (C = 3)" if self.full else \
            f"single leg: depot -> stop {self.stop + 1}"
        text(screen, f"Same number of node expansions per frame for every algorithm  -  {mode}",
             (16, 66), 18, FG, True)
        done_order = []
        for k, run in enumerate(self.runs):
            v = self.views[k]
            v.draw_base(screen)
            upto = min(len(run["cells"]), int(t * self.rate))
            screen.blit(self._layer(k, upto), v.box.topleft)
            if upto > 0:
                last = run["cells"][upto - 1]
                pygame.draw.rect(screen, (255, 255, 255), v.rect(last), 2)
            v.depot(screen, w.depot)
            goals = range(6) if self.full else [self.stop]
            for g in goals:
                v.star(screen, w.stops[g], (255, 20, 147), str(g + 1), size=v.cs * 0.9)
            finished = upto >= len(run["cells"])
            if finished:
                v.path(screen, run["path"], (230, 30, 30), 3)
                done_order.append(k)
            r = pygame.Rect(v.box.x, v.box.bottom + 10, v.box.width, 150)
            pygame.draw.rect(screen, PANEL, r, border_radius=10)
            text(screen, run["name"], (r.x + 14, r.y + 10), 22, self.COLS[k], True)
            res = run["res"]
            text(screen, f"expanded  {upto:,} / {len(run['cells']):,}", (r.x + 14, r.y + 46), 17, FG)
            bar(screen, (r.x + 14, r.y + 74, r.width - 28, 12), upto / max(1, len(run["cells"])), self.COLS[k])
            if finished:
                text(screen, f"DONE  -  path cost {res.cost:.0f}, {len(res.actions)} moves",
                     (r.x + 14, r.y + 98), 17, GOOD, True)
                opt = min(x["res"].cost for x in self.runs)
                text(screen, "optimal" if abs(res.cost - opt) < 1e-6 else "NOT optimal (fewest moves, not cheapest)",
                     (r.x + 14, r.y + 122), 15, GOOD if abs(res.cost - opt) < 1e-6 else WARN)
            else:
                text(screen, "searching ...", (r.x + 14, r.y + 98), 17, MUTED)
        text(screen, "Brighter cells were expanded more often (one cell = many states: delivered set x load)."
             if self.full else "Coloured cells = expanded nodes; white square = the node being expanded now; "
             "red = the solution.", (16, 832), 15, MUTED)


# =============================================================================== 3. game tree
class _Tracing(GameSearch):
    """GameSearch that records the tree it searches (no change to the algorithm itself)."""

    def begin(self, a, r):
        self.log = [{"id": 0, "parent": None, "kind": "max", "depth": 0, "children": [], "value": None,
                     "cell": (a, r)}]
        self.events = [("visit", 0)]
        self.stack = [0]

    def _add(self, kind, a, r, value=None):
        p = self.stack[-1]
        nid = len(self.log)
        self.log.append({"id": nid, "parent": p, "kind": kind, "depth": self.log[p]["depth"] + 1,
                         "children": [], "value": value, "cell": (a, r)})
        self.log[p]["children"].append(nid)
        self.events.append(("visit", nid))
        return nid

    def _terminal(self, a, r, prev_a=None, prev_r=None):
        t = super()._terminal(a, r, prev_a, prev_r)
        if t is not None and getattr(self, "stack", None):
            nid = self._add("leaf", a, r, t)
            self.events.append(("value", nid))
        return t

    def minimax(self, a, r, depth, max_turn, ply=0):
        nid = self._add("max" if max_turn else "min", a, r)
        if depth == 0 or not self._inside(a):
            self.log[nid]["kind"] = "leaf"
        self.stack.append(nid)
        v = super().minimax(a, r, depth, max_turn, ply)
        self.stack.pop()
        self.log[nid]["value"] = v
        self.events.append(("value", nid))
        return v

    def alphabeta(self, a, r, depth, alpha, beta, max_turn, ply=0):
        nid = self._add("max" if max_turn else "min", a, r)
        if depth == 0 or not self._inside(a):
            self.log[nid]["kind"] = "leaf"
        self.stack.append(nid)
        v = super().alphabeta(a, r, depth, alpha, beta, max_turn, ply)
        self.stack.pop()
        self.log[nid]["value"] = v
        self.log[nid]["ab"] = (alpha, beta)
        self.events.append(("value", nid))
        return v


class TreeScene(Scene):
    """The same position searched by Minimax, then by Alpha-Beta: pruned branches are crossed out."""
    title = "Minimax vs Alpha-Beta tree"
    fps_base = 14.0

    def __init__(self):
        self.depth = 3
        self.ordering = True
        self.view = None

    def keys(self):
        return [("D", f"search depth 2 / 3 / 4  (now {self.depth}; the rival's depth is 3)"),
                ("O", f"move ordering on / off  (now {'on' if self.ordering else 'off'})"),
                ("R", "another position")]

    def on_key(self, key):
        if key == pygame.K_d:
            self.depth = {2: 3, 3: 4, 4: 2}[self.depth]
            return True
        if key == pygame.K_o:
            self.ordering = not self.ordering
            return True
        return False

    def _position(self, seed):
        w = self.world
        rng = np.random.default_rng(seed)
        prob = DeliveryProblem(w)
        hf = HeuristicFactory(prob)
        free = [tuple(map(int, x)) for x in np.argwhere(w.free)]
        for _ in range(2000):
            a = free[int(rng.integers(len(free)))]
            if len(w.neighbors(a)) < 3 or a == w.depot:
                continue
            nb = [c for c in free if 2 <= abs(c[0] - a[0]) + abs(c[1] - a[1]) <= 3]
            if not nb:
                continue
            r = nb[int(rng.integers(len(nb)))]
            k = int(rng.integers(len(w.stops)))
            return a, r, k, hf.D[k]
        raise RuntimeError("no position")

    def prepare(self, seed):
        self.world = build_world(Settings())
        w = self.world
        a, r, k, dist = self._position(seed)
        self.pos = (a, r, k)
        ev = AgentEval(w, tuned_weights())
        ev.set_target(dist)
        target = w.stops[k]
        runs = {}
        for algo in ("minimax", "alphabeta"):
            g = _Tracing(w, ev, window=w.settings.game_window, ordering=self.ordering)
            g.begin(a, r)
            act, val, nodes = g.decide_agent(a, r, target, self.depth, algorithm=algo)
            g.log[0]["value"] = val
            g.events.append(("value", 0))
            runs[algo] = {"log": g.log, "events": g.events, "act": act, "value": val, "nodes": nodes}
        self.runs = runs
        mm, ab = runs["minimax"]["log"], runs["alphabeta"]["log"]
        # map Alpha-Beta nodes onto the Minimax tree (same move order -> same child index)
        self.ab_to_mm = {0: 0}
        stack = [0]
        while stack:
            n = stack.pop()
            for j, ch in enumerate(ab[n]["children"]):
                if j < len(mm[self.ab_to_mm[n]]["children"]):
                    self.ab_to_mm[ch] = mm[self.ab_to_mm[n]]["children"][j]
                    stack.append(ch)
        # layout of the full Minimax tree
        self.xy = {}
        leaves = []

        def order(n):
            ch = mm[n]["children"]
            if not ch:
                leaves.append(n)
            for c in ch:
                order(c)
        order(0)
        L = len(leaves)
        x0, x1 = 40, W - 40
        for i, n in enumerate(leaves):
            self.xy[n] = [x0 + (x1 - x0) * (i + 0.5) / L, 0]

        for n in reversed(range(len(mm))):
            ch = mm[n]["children"]
            if ch:
                self.xy[n] = [sum(self.xy[c][0] for c in ch) / len(ch), 0]
        maxd = max(m["depth"] for m in mm)
        for n in range(len(mm)):
            self.xy[n][1] = 300 + mm[n]["depth"] * (480 / max(1, maxd))
        # pruned Minimax nodes = not reached by Alpha-Beta
        reached = set(self.ab_to_mm.values())
        self.pruned = set(range(len(mm))) - reached
        # Alpha-Beta finish order -> when its cut-offs become visible
        self.ev_mm = runs["minimax"]["events"]
        self.ev_ab = [(e, self.ab_to_mm.get(n)) for e, n in runs["alphabeta"]["events"] if n in self.ab_to_mm]
        self.pruned_at = {}
        for i, (e, n) in enumerate(self.ev_ab):
            if e == "value":
                for c in mm[n]["children"]:
                    if c in self.pruned and c not in self.pruned_at:
                        self.pruned_at[c] = i
        self.gap = 25

    def length(self):
        return len(self.ev_mm) + self.gap + len(self.ev_ab) + 60

    def _sub(self, n, mm):
        out = [n]
        for c in mm[n]["children"]:
            out += self._sub(c, mm)
        return out

    def draw(self, screen, t):
        mm = self.runs["minimax"]["log"]
        i = int(t)
        phase_ab = i >= len(self.ev_mm) + self.gap
        if not phase_ab:
            evs = self.ev_mm[:i + 1]
        else:
            evs = self.ev_ab[:i - len(self.ev_mm) - self.gap + 1]
        visited = {n for e, n in evs if e == "visit"}
        valued = {n for e, n in evs if e == "value"}
        current = evs[-1][1] if evs else 0
        pruned_now = set()
        if phase_ab:
            k = i - len(self.ev_mm) - self.gap
            for n, at in self.pruned_at.items():
                if at <= k:
                    pruned_now.update(self._sub(n, mm))
        # edges
        for n in range(1, len(mm)):
            p = mm[n]["parent"]
            a, b = self.xy[p], self.xy[n]
            if n in pruned_now:
                col = (110, 40, 40)
            elif n in visited:
                col = (150, 160, 180)
            elif phase_ab:
                col = (50, 56, 68)
            else:
                continue
            pygame.draw.line(screen, col, a, b, 1)
        for n in pruned_now:
            if mm[n]["parent"] is not None and mm[n]["parent"] not in pruned_now:
                a, b = self.xy[mm[n]["parent"]], self.xy[n]
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                pygame.draw.line(screen, BAD, (mx - 5, my - 5), (mx + 5, my + 5), 2)
                pygame.draw.line(screen, BAD, (mx - 5, my + 5), (mx + 5, my - 5), 2)
        # nodes
        for n in range(len(mm)):
            if n not in visited and not (phase_ab and n not in pruned_now):
                if not phase_ab:
                    continue
            x, y = self.xy[n]
            kind = mm[n]["kind"]
            if n in pruned_now:
                col = (90, 50, 50)
            elif n in visited:
                col = {"max": (86, 156, 255), "min": (240, 90, 90), "leaf": (200, 200, 200)}[kind]
            else:
                col = (60, 66, 80)
            R = 9 if mm[n]["depth"] <= 1 else (6 if mm[n]["depth"] == 2 else 4)
            if kind == "max":
                pygame.draw.polygon(screen, col, [(x, y - R), (x - R, y + R), (x + R, y + R)])
            elif kind == "min":
                pygame.draw.polygon(screen, col, [(x, y + R), (x - R, y - R), (x + R, y - R)])
            else:
                pygame.draw.circle(screen, col, (x, y), R * 0.8)
            if n == current:
                pygame.draw.circle(screen, (255, 255, 255), (x, y), R + 5, 2)
            if n in valued and mm[n]["depth"] <= 1:
                log = self.runs["alphabeta" if phase_ab else "minimax"]["log"]
                inv = {v: k for k, v in self.ab_to_mm.items()} if phase_ab else None
                val = log[inv[n]]["value"] if phase_ab and n in inv else mm[n]["value"]
                if val is not None:
                    s = "WIN" if val > 5000 else ("CAUGHT" if val < -5000 else f"{val:.1f}")
                    text(screen, s, (x, y - R - 16), 13, FG, False, "center")
        self._header(screen, phase_ab, len(visited), len(pruned_now), i)

    def _header(self, screen, phase_ab, n_vis, n_pruned, i):
        mm_n = len(self.runs["minimax"]["log"])
        ab_n = len(self.runs["alphabeta"]["log"])
        r = pygame.Rect(16, 64, W - 32, 150)
        pygame.draw.rect(screen, PANEL, r, border_radius=10)
        a, rv, k = self.pos
        title = "Phase 2: ALPHA-BETA on the same position" if phase_ab else "Phase 1: MINIMAX (searches everything)"
        text(screen, title, (r.x + 16, r.y + 12), 22, ACCENT if phase_ab else (240, 90, 90), True)
        text(screen, f"van {a}  vs  chaser {rv}   target: stop {k + 1}   depth {self.depth} plies   "
                     f"move ordering {'ON' if self.ordering else 'OFF'}", (r.x + 16, r.y + 46), 16, FG)
        text(screen, f"Minimax nodes: {mm_n}", (r.x + 16, r.y + 80), 20, (240, 90, 90), True)
        text(screen, f"Alpha-Beta nodes: {ab_n}", (r.x + 280, r.y + 80), 20, ACCENT, True)
        save = 100 * (1 - ab_n / max(1, mm_n))
        text(screen, f"pruned: {save:.0f}%", (r.x + 560, r.y + 80), 20, GOOD, True)
        same = abs(self.runs["minimax"]["value"] - self.runs["alphabeta"]["value"]) < 1e-6
        text(screen, f"same best value: {'yes' if same else 'no'}   "
                     f"(root value {self.runs['alphabeta']['value']:.2f})", (r.x + 760, r.y + 82), 17, FG)
        text(screen, "blue triangle = MAX (our van)   red = MIN (chaser)   dot = leaf (evaluation / "
                     "terminal)   red X = branch pruned by an alpha or beta cut-off",
             (r.x + 16, r.y + 116), 15, MUTED)
        text(screen, f"visited so far: {n_vis}" + (f"   pruned so far: {n_pruned}" if phase_ab else ""),
             (W - 32, r.y + 14), 16, FG, False, "topright")


def all_scenes():
    return [TourScene(), SearchScene(), TreeScene()]
