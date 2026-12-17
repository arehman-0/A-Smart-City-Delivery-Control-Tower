"""Semester-project animation scenes: a full fleet day, the rival chase, the CSP being solved,
and the risk map over a day.  Every scene runs the real project code (tower/)."""
from __future__ import annotations

import math
import threading

import numpy as np
import pygame

from animation.engine import (ACCENT, BAD, BG, FG, GOOD, MAP_BOX, MUTED, PANEL, PANEL_X, VAN_COLS,
                              W, WARN, GridView, Scene, bar, lerp, lerp_cell, text)

CLASS_COL = {"standard": (235, 235, 235), "hazmat": (255, 150, 40), "fragile": (190, 120, 255),
             "cold_chain": (90, 220, 230)}
STATUS_COL = {"on_time": (64, 200, 120), "late": (255, 140, 40), "early": (170, 110, 255)}

_TOWER = {}
_LOCK = threading.Lock()


def get_tower():
    """One ControlTower (instance + Bayesian network) shared by every scene."""
    with _LOCK:
        if "t" not in _TOWER:
            from tower.system import ControlTower
            _TOWER["t"] = ControlTower()
        return _TOWER["t"]


def panel_box(screen, y, h, title=None, x=PANEL_X, w=None):
    r = pygame.Rect(x, y, w or (W - x - 16), h)
    pygame.draw.rect(screen, PANEL, r, border_radius=10)
    if title:
        text(screen, title, (r.x + 14, r.y + 8), 17, ACCENT, True)
    return r


def diamond(screen, xy, size, color, outline=None):
    x, y = xy
    pts = [(x, y - size), (x + size, y), (x, y + size), (x - size, y)]
    pygame.draw.polygon(screen, color, pts)
    if outline:
        pygame.draw.polygon(screen, outline, pts, 1)


# =============================================================================== 1. fleet day
class DayScene(Scene):
    """A whole simulated day of the control tower: CSP schedule, risk-aware routing, slips,
    chasers (a swarm of 4 in slot 2), depot outage, van breakdown and every reschedule."""
    title = "Fleet day (Task 4)"
    fps_base = 40.0
    CONFIGS = ["C2", "C1", "C0"]

    def __init__(self):
        self.config = "C2"
        self.day = 0
        self.events_on = True
        self.risk_on = False
        self.view = None

    def keys(self):
        from tower.daysim import CONFIGS
        return [("C", f"configuration C2 / C1 / C0   (now {self.config}: {CONFIGS[self.config]})"),
                ("D", f"disruptions on / off   (now {'on' if self.events_on else 'off'})"),
                ("N", f"next day   (now day {self.day})"),
                ("V", "show / hide the Bayesian-network delay map"),
                ("", "diamonds = parcels (white std, orange hazmat, purple fragile); dots = delivered")]

    def on_key(self, key):
        if key == pygame.K_c:
            self.config = self.CONFIGS[(self.CONFIGS.index(self.config) + 1) % 3]
            return True
        if key == pygame.K_d:
            self.events_on = not self.events_on
            return True
        if key == pygame.K_n:
            self.day += 1
            return True
        if key == pygame.K_v:
            self.risk_on = not self.risk_on
        return False

    def prepare(self, seed):
        from tower.daysim import DaySim
        T = get_tower()
        self.T = T
        self.P = T.project
        self.L = self.P.settings.slot_length
        if self.view is None:
            self.view = GridView(T.city.world)
            self.view.build()
        sim = DaySim(T, self.day, self.config, events=None if self.events_on else [], record=True,
                     seed=seed * 7919 + self.day)
        self.res = sim.run(frame_every=3.0)
        self.sim = sim
        self.frames = self.res.frames
        self.times = np.array([f["t"] for f in self.frames])
        self.deliv = {d["parcel"]: d for d in self.res.deliveries}
        self.tl = self.res.timeline
        self.tl_t = np.array([x[0] for x in self.tl]) if self.tl else np.zeros(0)
        self.blocked = set(sim.blocked)
        self._risk_cache = {}
        self._gantt = None

    def length(self):
        return len(self.frames)

    # ------------------------------------------------------------------ helpers
    def _risk_surface(self, slot):
        if slot not in self._risk_cache:
            pm = self.T.riskmap.p_map(self.res.weather, slot)
            v = self.view
            surf = pygame.Surface(v.box.size, pygame.SRCALPHA)
            cs = v.cs
            for r in range(v.n):
                for c in range(v.n):
                    surf.fill((240, 50, 50, int(140 * pm[r][c])),
                              (int(c * cs), int(r * cs), int(math.ceil(cs)), int(math.ceil(cs))))
            self._risk_cache[slot] = surf
        return self._risk_cache[slot]

    def _gantt_surface(self, w, h):
        """Each van's whole day as a coloured strip (driving / charging / idle / broken)."""
        if self._gantt is not None:
            return self._gantt
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        Tend = max(self.times[-1], self.P.horizon * self.L)
        F = self.P.fleet_size
        rowh = h / F
        prev = None
        for i, fr in enumerate(self.frames):
            x0 = int(w * fr["t"] / Tend)
            x1 = int(w * (self.frames[i + 1]["t"] if i + 1 < len(self.frames) else Tend) / Tend) + 1
            for v in range(F):
                if fr["broken"][v]:
                    col = (150, 40, 40)
                elif fr["charging"][v]:
                    col = (60, 170, 90)
                elif fr["routes"][v]:
                    col = VAN_COLS[v % len(VAN_COLS)]
                else:
                    col = (55, 62, 78)
                pygame.draw.rect(surf, col, (x0, int(v * rowh) + 3, max(1, x1 - x0), int(rowh) - 6))
        self._gantt = (surf, Tend)
        return self._gantt

    # ------------------------------------------------------------------ draw
    def draw(self, screen, t):
        v = self.view
        i = int(t)
        f = t - i
        fr = self.frames[i]
        nx = self.frames[min(i + 1, len(self.frames) - 1)]
        T = fr["t"]
        slot = min(self.P.horizon - 1, int(T // self.L))
        v.draw_base(screen)
        if self.risk_on:
            screen.blit(self._risk_surface(slot), v.box.topleft)
        # routes
        for k, route in enumerate(fr["routes"]):
            if route:
                v.path(screen, route, VAN_COLS[k % len(VAN_COLS)], 2)
        # depot (closed during a depot outage)
        v.depot(screen, self.T.city.depot)
        if slot in self.blocked and T < self.P.horizon * self.L:
            rr = v.rect(self.T.city.depot).inflate(30, 10).move(30, 0)
            text(screen, "CLOSED", rr.center, 14, BAD, True, "center")
        # parcels
        loaded = {p for ld in fr["loads"] for p in ld}
        for pid, p in self.sim.parcels.items():
            d = self.deliv.get(pid)
            x, y = v.xy(p.cell)
            if d and d["time"] <= T:
                pygame.draw.circle(screen, STATUS_COL[d["status"]], (x, y), 5)
                pygame.draw.circle(screen, (0, 0, 0), (x, y), 5, 1)
            elif pid in loaded:
                continue
            else:
                open_now = p.earliest * self.L <= T <= (p.latest + 1) * self.L
                col = CLASS_COL.get(p.cls, (230, 230, 230))
                if not open_now:
                    col = tuple(int(c * 0.55) for c in col)
                diamond(screen, (x, y), 6, col, (0, 0, 0))
        # chasers and vans
        for k, ch in enumerate(fr["chasers"]):
            nch = nx["chasers"][k] if k < len(nx["chasers"]) else ch
            v.rival(screen, lerp_cell(ch, nch, f))
        for k, cell in enumerate(fr["vans"]):
            pos = lerp_cell(cell, nx["vans"][k], f)
            col = VAN_COLS[k % len(VAN_COLS)]
            ring = (60, 220, 100) if fr["charging"][k] else None
            x, y = v.agent(screen, pos, col, str(len(fr["loads"][k])), radius=v.cs * 0.7, ring=ring)
            text(screen, f"V{k}", (x + 10, y - 20), 13, (0, 0, 0), True)
            if fr["broken"][k]:
                pygame.draw.line(screen, BAD, (x - 10, y - 10), (x + 10, y + 10), 4)
                pygame.draw.line(screen, BAD, (x - 10, y + 10), (x + 10, y - 10), 4)
        self._banner(screen, T)
        self._panel(screen, i, T, slot)

    def _banner(self, screen, T):
        if not len(self.tl_t):
            return
        recent = [(tt, m) for tt, m in self.tl if T - 250 <= tt <= T and m.startswith("DISRUPTION")]
        if recent:
            tt, m = recent[-1]
            kind = m.split()[1]
            label = {"rival_swarm": "RIVAL SWARM - 4 chasers for this slot",
                     "depot_outage": "DEPOT OUTAGE - no loading or charging",
                     "vehicle_breakdown": "VAN BREAKDOWN - rescheduling its parcels",
                     "rush_parcel": "RUSH PARCELS ARRIVED", "road_closure": "ROAD CLOSED"}.get(kind, m)
            a = max(0.0, 1 - (T - tt) / 250)
            r = pygame.Rect(MAP_BOX.x + 60, MAP_BOX.y + 14, MAP_BOX.width - 120, 46)
            s = pygame.Surface(r.size, pygame.SRCALPHA)
            s.fill((200, 40, 40, int(220 * a + 30)))
            screen.blit(s, r.topleft)
            text(screen, label, r.center, 22, (255, 255, 255), True, "center")

    def _panel(self, screen, i, T, slot):
        from tower.daysim import CONFIGS
        from tower.risk import rush_slots
        P = self.P
        r = panel_box(screen, 64, 138)
        text(screen, f"{self.config}: {CONFIGS[self.config]}", (r.x + 14, r.y + 8), 18, ACCENT, True)
        rush = " (rush hour)" if slot in rush_slots(P.horizon) else ""
        text(screen, f"day {self.day}   weather {self.res.weather}   slot {slot}{rush}   t = {T:.0f}",
             (r.x + 14, r.y + 36), 16, FG)
        done = [d for d in self.res.deliveries if d["time"] <= T]
        on = sum(d["status"] == "on_time" for d in done)
        late = sum(d["status"] == "late" for d in done)
        early = sum(d["status"] == "early" for d in done)
        inter = sum(1 for tt, m in self.tl if tt <= T and "INTERCEPTED" in m)
        resch = sum(1 for tt, m in self.tl if tt <= T and m.startswith("CSP schedule (") and "(initial)" not in m)
        stats = [("on time", on, GOOD), ("late", late, WARN), ("early", early, (170, 110, 255)),
                 ("intercepted", inter, BAD), ("reschedules", resch, ACCENT)]
        x = r.x + 14
        for lab, val, col in stats:
            text(screen, str(val), (x + 40, r.y + 66), 28, col, True, "midtop")
            text(screen, lab, (x + 40, r.y + 102), 13, MUTED, False, "midtop")
            x += 118
        bar(screen, (r.x + 14, r.y + 124, r.width - 28, 6), len(done) / max(1, self.res.parcels), GOOD)
        # vans
        r2 = panel_box(screen, 212, 172, "Vans")
        fr = self.frames[i]
        for k in range(P.fleet_size):
            y = r2.y + 36 + k * 33
            col = VAN_COLS[k % len(VAN_COLS)]
            pygame.draw.circle(screen, col, (r2.x + 24, y + 10), 9)
            caps = "+".join(c for c in P.capabilities[k] if c != "standard") or "standard"
            if fr["broken"][k]:
                st, sc = "BROKEN", BAD
            elif fr["charging"][k]:
                st, sc = "charging in a bay", GOOD
            elif fr["routes"][k]:
                st, sc = f"driving, {len(fr['loads'][k])} on board", FG
            else:
                st, sc = "at the depot", MUTED
            text(screen, f"V{k} ({caps})", (r2.x + 42, y), 15, FG, True)
            text(screen, st, (r2.x + 230, y), 15, sc)
            bar(screen, (r2.right - 110, y + 5, 94, 10), fr["battery"][k] / P.settings.battery_capacity,
                (90, 200, 255))
        # Gantt of the day
        r3 = panel_box(screen, 394, 150, "The day of every van (blue..=driving, green=charging)")
        gw, gh = r3.width - 28, 98
        surf, Tend = self._gantt_surface(gw, gh)
        screen.blit(surf, (r3.x + 14, r3.y + 34))
        for s_ in range(P.horizon + 1):
            gx = r3.x + 14 + gw * s_ * self.L / Tend
            pygame.draw.line(screen, (80, 88, 104), (gx, r3.y + 32), (gx, r3.y + 34 + gh), 1)
        cx = r3.x + 14 + gw * T / Tend
        pygame.draw.line(screen, (255, 255, 255), (cx, r3.y + 28), (cx, r3.y + 36 + gh), 2)
        # event feed
        r4 = panel_box(screen, 554, 272, "Control-tower log")
        k = int(np.searchsorted(self.tl_t, T, side="right")) if len(self.tl_t) else 0
        feed = self.tl[max(0, k - 9):k]
        for j, (tt, m) in enumerate(feed):
            col = BAD if m.startswith("DISRUPTION") else (WARN if "INTERCEPTED" in m else
                                                         (ACCENT if m.startswith("CSP") or "reschedule" in m else FG))
            s = f"t={tt:5.0f}  {m}"
            text(screen, s[:78], (r4.x + 14, r4.y + 34 + j * 25), 14, col)
        if i == len(self.frames) - 1:
            rr = pygame.Rect(MAP_BOX.x + 120, MAP_BOX.y + 290, MAP_BOX.width - 240, 170)
            s = pygame.Surface(rr.size, pygame.SRCALPHA)
            s.fill((10, 12, 18, 230))
            screen.blit(s, rr.topleft)
            pygame.draw.rect(screen, ACCENT, rr, 2, border_radius=8)
            text(screen, "END OF DAY", (rr.centerx, rr.y + 30), 28, FG, True, "center")
            text(screen, f"on time {100 * self.res.on_time_rate:.1f}%   late {self.res.late}   "
                         f"undelivered {self.res.undelivered}", (rr.centerx, rr.y + 80), 18, FG, False, "center")
            text(screen, f"route cost {self.res.route_cost:.0f}   interceptions {self.res.interceptions}   "
                         f"reschedules {self.res.reschedules}", (rr.centerx, rr.y + 112), 18, FG, False, "center")
            text(screen, "press C / D / N for another configuration or day", (rr.centerx, rr.y + 145), 14,
                 MUTED, False, "center")


# =============================================================================== 2. chase
class ChaseScene(Scene):
    """Task 1: one delivery trip vs the chaser.  The 7x7 game board (centred between van and
    chaser) is shown enlarged with the evaluation function of the current position."""
    title = "Rival chase (Task 1)"
    fps_base = 5.0
    POLICIES = ["alphabeta", "minimax", "planner"]

    def __init__(self):
        self.policy = "alphabeta"
        self.slip = None
        self.view = None

    def keys(self):
        return [("A", f"van policy alphabeta / minimax / planner   (now {self.policy})"),
                ("[ / ]", "slip probability - / +"),
                ("", "blue box = the 7x7 game board; bars = our 7 evaluation features x weights")]

    def on_key(self, key):
        if key == pygame.K_a:
            self.policy = self.POLICIES[(self.POLICIES.index(self.policy) + 1) % 3]
            return True
        if key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
            base = self.slip if self.slip is not None else self.T.city.world.slip
            self.slip = round(min(0.6, max(0.0, base + (0.05 if key == pygame.K_RIGHTBRACKET else -0.05))), 2)
            return True
        return False

    def prepare(self, seed):
        from tower.csp import FleetCSP
        from tower.parcels import daily_parcels
        from tower.rival import TripGame, VanEval
        T = get_tower()
        self.T = T
        city = T.city
        if self.view is None:
            self.view = GridView(city.world)
            self.view.build()
        P = T.project
        csp = FleetCSP(P, city, daily_parcels(P, city, 0))
        sol = csp.backtracking()
        trips = {}
        for pid, val in sol.assignment.items():
            trips.setdefault(val, []).append(csp.by_id[pid].cell)
        trips = sorted([t for t in trips.values() if len(t) >= 3], key=len, reverse=True) or list(trips.values())
        best = None
        for k in range(40):            # look for a game where the chaser actually engages
            g = TripGame(city, trips[(seed + k) % len(trips)], weights=T.weights, policy=self.policy,
                         seed=seed * 101 + k, record=True, slip=self.slip)
            r = g.run()
            eng = sum(fr["engaged"] for fr in r.trace)
            if best is None or eng > best[0]:
                best = (eng, g, r)
            if eng >= 8:
                break
        _, self.game, self.res = best
        g = self.game
        first = self.res.trace[0] if self.res.trace else {}
        self.frames = [{"van": city.depot, "chaser": g.chaser_home, "battery": g.battery0, "slipped": False,
                        "engaged": False, "delivered": 0, "nodes": 0, "center": None,
                        "remaining": list(g.stops), "plan": first.get("plan", [])}] + self.res.trace
        self.eval = VanEval(city, T.weights)
        self.cum = np.cumsum([fr.get("nodes", 0) for fr in self.frames])
        self.slips = np.cumsum([fr.get("slipped", False) for fr in self.frames])
        self.reps = np.cumsum([fr.get("replan", False) for fr in self.frames])

    def length(self):
        return len(self.frames)

    def draw(self, screen, t):
        from tower.rival import FEATURES
        city, v = self.T.city, self.view
        w = city.world
        i = int(t)
        f = t - i
        a = self.frames[i]
        b = self.frames[min(i + 1, len(self.frames) - 1)]
        v.draw_base(screen)
        v.path(screen, [fr["van"] for fr in self.frames[:i + 1]], (40, 170, 90), 3)
        if a.get("plan"):
            v.path(screen, [a["van"]] + list(a["plan"]), (230, 50, 50), 2)
        v.depot(screen, w.depot)
        for s in self.game.stops:
            v.star(screen, s, (120, 120, 120) if s not in a["remaining"] else (255, 20, 147))
        center = b.get("center")
        if center is not None and i + 1 < len(self.frames):
            h = 3
            tl = v.rect((max(0, center[0] - h), max(0, center[1] - h))).topleft
            br = v.rect((min(w.n - 1, center[0] + h), min(w.n - 1, center[1] + h))).bottomright
            pygame.draw.rect(screen, ACCENT, (tl[0], tl[1], br[0] - tl[0], br[1] - tl[1]), 3)
        v.rival(screen, lerp_cell(a["chaser"], b["chaser"], f))
        x, y = v.agent(screen, lerp_cell(a["van"], b["van"], f), (40, 190, 110),
                       ring=ACCENT if b.get("engaged") else None)
        if b.get("slipped") and i + 1 < len(self.frames):
            text(screen, "SLIP!", (x, y - 26), 18, WARN, True, "center")
        # ---- panel: status
        r = panel_box(screen, 64, 172, f"Trip of {len(self.game.stops)} stops vs the chaser (depth {w.rival_depth})")
        rows = [("policy", self.policy + (" + our move ordering" if self.policy == "alphabeta" else "")),
                ("step", f"{i} / {len(self.frames) - 1}"),
                ("delivered", f"{a['delivered']} / {len(self.game.stops)}"),
                ("slips / replans", f"{int(self.slips[i])} / {int(self.reps[i])}"),
                ("game-tree nodes this move / total", f"{b.get('nodes', 0) if i + 1 < len(self.frames) else 0}"
                                                      f" / {int(self.cum[i]):,}")]
        for k, (lab, val) in enumerate(rows):
            text(screen, lab, (r.x + 14, r.y + 34 + 23 * k), 15, MUTED)
            text(screen, val, (r.right - 14, r.y + 34 + 23 * k), 15, FG, True, "topright")
        text(screen, "battery", (r.x + 14, r.bottom - 22), 13, MUTED)
        bar(screen, (r.x + 80, r.bottom - 17, r.width - 94, 7), a["battery"] / self.game.battery0, (90, 200, 255))
        # ---- 7x7 board inset
        r2 = panel_box(screen, 242, 300, "The 7x7 game board", w=300)
        cen = center or a["van"]
        cs = 36
        ox, oy = r2.x + 14, r2.y + 36
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                cell = (cen[0] + dr, cen[1] + dc)
                rect = pygame.Rect(ox + (dc + 3) * cs, oy + (dr + 3) * cs, cs - 2, cs - 2)
                if not w.in_bounds(cell) or not w.free[cell]:
                    pygame.draw.rect(screen, (40, 42, 48), rect)
                    continue
                from animation.engine import TERRAIN
                pygame.draw.rect(screen, TERRAIN[int(w.grid[cell])], rect)
                if cell == a["van"]:
                    pygame.draw.circle(screen, (40, 190, 110), rect.center, 14)
                    for nxt, _c, act in w.neighbors(cell):
                        d = (nxt[0] - cell[0], nxt[1] - cell[1])
                        if abs(d[0]) + abs(d[1]) == 1:
                            pygame.draw.line(screen, (255, 255, 255), rect.center,
                                             (rect.centerx + d[1] * 16, rect.centery + d[0] * 16), 2)
                if cell == a["chaser"]:
                    pygame.draw.circle(screen, (240, 70, 70), rect.center, 14)
                if cell in a["remaining"]:
                    pygame.draw.rect(screen, (255, 20, 147), rect, 3)
        # ---- evaluation function bars
        r3 = panel_box(screen, 242, 300, "Evaluation E(s) = sum w_i f_i", x=PANEL_X + 312, w=W - PANEL_X - 328)
        tg = list(a["remaining"]) + [w.depot]
        self.eval.set_targets(tg)
        feats = self.eval.features(a["van"], a["chaser"], a["battery"], 0)
        wts = self.eval.weights.vec()
        contrib = [x * y for x, y in zip(feats, wts)]
        m = max(1.0, max(abs(c) for c in contrib))
        midx = r3.x + r3.width * 0.62
        for k, (name, fv, wv, c) in enumerate(zip(FEATURES, feats, wts, contrib)):
            yy = r3.y + 40 + k * 32
            text(screen, f"{name}", (r3.x + 14, yy), 14, FG)
            text(screen, f"{fv:+.1f} x {wv:g}", (r3.x + 100, yy), 13, MUTED)
            ln = (r3.right - 20 - midx) * abs(c) / m
            col = GOOD if c >= 0 else BAD
            rect = pygame.Rect(midx, yy + 2, ln, 14) if c >= 0 else pygame.Rect(midx - ln, yy + 2, ln, 14)
            pygame.draw.rect(screen, col, rect, border_radius=3)
        pygame.draw.line(screen, MUTED, (midx, r3.y + 36), (midx, r3.y + 270), 1)
        text(screen, f"E = {sum(contrib):.1f}", (r3.right - 14, r3.bottom - 26), 17, FG, True, "topright")
        # ---- explanation / outcome
        r4 = panel_box(screen, 554, 272, "What is happening")
        lines = []
        if b.get("engaged") and i + 1 < len(self.frames):
            lines += [f"Chaser within 5 cells -> the van plays {self.policy} on the 7x7 board",
                      f"(depth {self.game.depth} plies, {b.get('nodes', 0)} nodes for this move).",
                      "The board is centred between van and chaser so both are on it."]
        else:
            lines += ["Chaser far away: the van follows its OEL A* route (red line)."]
        if b.get("slipped") and i + 1 < len(self.frames):
            lines += ["SLIP: the move went sideways. Minimax assumed it would not,",
                      "so the van replans from where it landed (the slip-danger feature",
                      "f7 penalises staying within 2 cells of the chaser for this reason)."]
        for k, ln in enumerate(lines):
            text(screen, ln, (r4.x + 14, r4.y + 40 + 25 * k), 15, FG)
        if i == len(self.frames) - 1:
            out = self.res.outcome.upper()
            col = GOOD if out == "WIN" else (BAD if out == "LOSS" else WARN)
            text(screen, out, (r4.centerx, r4.bottom - 70), 44, col, True, "center")
            text(screen, self.res.reason.replace("_", " "), (r4.centerx, r4.bottom - 30), 16, FG, False, "center")


# =============================================================================== 3. schedule
class ScheduleScene(Scene):
    """Task 2: watch backtracking search build the fleet schedule (MRV, forward checking, LCV)."""
    title = "CSP schedule (Task 2)"
    METHODS = [("MRV + FC + LCV", dict(mrv=True, fc=True, lcv=True)),
               ("MRV + FC", dict(mrv=True, fc=True, lcv=False)),
               ("MRV only", dict(mrv=True, fc=False, lcv=False)),
               ("chronological", dict(mrv=False, fc=False, lcv=False))]

    def __init__(self):
        self.m = 0
        self.stress = True
        self.view = None

    def keys(self):
        return [("M", f"solver   (now {self.METHODS[self.m][0]})"),
                ("I", f"instance daily (35) / stress (107)   (now {'stress' if self.stress else 'daily'})"),
                ("", "each chip = one parcel in a (van, slot) trip; red flash = backtrack")]

    def on_key(self, key):
        if key == pygame.K_m:
            self.m = (self.m + 1) % len(self.METHODS)
            return True
        if key == pygame.K_i:
            self.stress = not self.stress
            return True
        return False

    def prepare(self, seed):
        from tower.csp import FleetCSP
        from tower.parcels import daily_parcels, make_parcels
        T = get_tower()
        self.T = T
        P, city = T.project, T.city
        if self.view is None:
            self.view = GridView(city.world, pygame.Rect(PANEL_X + 330, 400, 270, 270))
            self.view.build(show_oneway=False, show_tunnels=False)
        ps = make_parcels(P, city, P.stress_parcels, f"stress{seed}", named_stops=False) if self.stress \
            else daily_parcels(P, city, seed)
        self.csp = FleetCSP(P, city, ps)
        self.events = []
        name, kw = self.METHODS[self.m]
        self.result = self.csp.backtracking(**kw, max_assignments=3000, time_limit=30, events=self.events)
        self.name = name
        self.fps_base = max(4.0, len(self.events) / 45.0)
        self._state_i = -1

    def length(self):
        return len(self.events) + 30

    def _replay(self, upto):
        if upto < self._state_i:
            self._state_i = -1
        if self._state_i < 0:
            self.assign, self.counts = {}, {"assign": 0, "backtrack": 0, "prune": 0}
            self.last = None
            self._state_i = 0
        for e in self.events[self._state_i:upto]:
            kind = e[0]
            if kind == "assign":
                self.assign[e[1]] = e[2]
                self.counts["assign"] += 1
            elif kind == "unassign":
                self.assign.pop(e[1], None)
            elif kind == "backtrack":
                self.counts["backtrack"] += 1
            elif kind == "prune":
                self.counts["prune"] += e[2]
            self.last = e
        self._state_i = upto

    def draw(self, screen, t):
        P = self.T.project
        i = int(t)
        self._replay(min(len(self.events), i + 1))
        F, H = P.fleet_size, P.horizon
        # ---- Gantt grid
        gx, gy, gw, gh = 16, 96, 760, 600
        cw, rh = gw / H, gh / F
        text(screen, f"{'Stress' if self.stress else 'Daily'} instance: {len(self.csp.ids)} parcels  -  "
                     f"backtracking with {self.name}", (16, 66), 18, FG, True)
        last_val = self.last[2] if self.last and self.last[0] in ("assign", "unassign") else None
        trips = {}
        for pid, val in self.assign.items():
            trips.setdefault(val, []).append(pid)
        for v in range(F):
            caps = "+".join(c for c in P.capabilities[v] if c != "standard") or "std"
            text(screen, f"V{v}", (gx, gy + v * rh + rh / 2 - 18), 16, VAN_COLS[v], True)
            text(screen, caps, (gx, gy + v * rh + rh / 2 + 2), 12, MUTED)
            for s in range(H):
                rect = pygame.Rect(gx + 56 + s * (gw - 56) / H, gy + v * rh, (gw - 56) / H - 4, rh - 6)
                col = (40, 46, 60)
                if last_val == (v, s):
                    col = (40, 110, 70) if self.last[0] == "assign" else (130, 40, 40)
                pygame.draw.rect(screen, col, rect, border_radius=6)
                ps = trips.get((v, s), [])
                for j, pid in enumerate(sorted(ps)):
                    p = self.csp.by_id[pid]
                    chip = pygame.Rect(rect.x + 6 + (j % 2) * (rect.width / 2 - 3), rect.y + 6 + (j // 2) * 30,
                                       rect.width / 2 - 9, 24)
                    pygame.draw.rect(screen, CLASS_COL.get(p.cls, FG), chip, border_radius=4)
                    text(screen, pid, chip.center, 12, (0, 0, 0), True, "center")
                if ps:
                    tc = self.csp.tour_cost(ps)
                    bar(screen, (rect.x + 6, rect.bottom - 12, rect.width - 12, 6), tc / self.csp.L,
                        WARN if tc > 0.9 * self.csp.L else GOOD)
        for s in range(H):
            text(screen, f"slot {s}", (gx + 56 + (s + 0.5) * (gw - 56) / H, gy + gh + 4), 13, MUTED, False, "midtop")
        # ---- panel
        r = panel_box(screen, 64, 320, "Search progress")
        n = len(self.csp.ids)
        rows = [("parcels assigned", f"{len(self.assign)} / {n}"),
                ("assignments tried", self.counts["assign"]),
                ("backtracks", self.counts["backtrack"]),
                ("values removed by forward checking", self.counts["prune"])]
        for k, (lab, val) in enumerate(rows):
            text(screen, lab, (r.x + 14, r.y + 40 + 28 * k), 16, MUTED)
            text(screen, val, (r.right - 14, r.y + 40 + 28 * k), 16, FG, True, "topright")
        bar(screen, (r.x + 14, r.y + 160, r.width - 28, 12), len(self.assign) / max(1, n), GOOD)
        e = self.last
        msg = ""
        if e:
            if e[0] == "select":
                msg = f"MRV picks parcel {e[1]}: only {e[2]} legal (van, slot) values left"
            elif e[0] == "assign":
                msg = f"try parcel {e[1]} -> van V{e[2][0]}, slot {e[2][1]}"
            elif e[0] == "prune":
                msg = f"forward checking removed {e[2]} values" + ("" if e[3] else " -> a domain is EMPTY")
            elif e[0] == "unassign":
                msg = f"undo parcel {e[1]} (dead end below)"
            elif e[0] == "backtrack":
                msg = f"no value works for parcel {e[1]} -> BACKTRACK"
        text(screen, msg, (r.x + 14, r.y + 190), 16, BAD if "BACK" in msg or "EMPTY" in msg else ACCENT, True)
        if i >= len(self.events) - 1:
            ok = self.result.solved
            text(screen, "SOLVED - 0 violations" if ok else f"STOPPED: {self.result.status}",
                 (r.x + 14, r.y + 230), 26, GOOD if ok else BAD, True)
            if ok:
                text(screen, f"checked against rules (a)-(f): {len(self.csp.violations(self.result.assignment))} "
                             "violations", (r.x + 14, r.y + 270), 15, FG)
        # ---- mini map of assignments
        r2 = panel_box(screen, 394, 290, "Parcels by van", w=320)
        legend = [("white chip = standard", CLASS_COL["standard"]), ("orange = hazmat", CLASS_COL["hazmat"]),
                  ("purple = fragile (V3 only)", CLASS_COL["fragile"])]
        for k, (lab, col) in enumerate(legend):
            pygame.draw.rect(screen, col, (r2.x + 14, r2.y + 44 + 28 * k, 18, 14), border_radius=3)
            text(screen, lab, (r2.x + 40, r2.y + 42 + 28 * k), 14, FG)
        text(screen, "bar under a trip = tour time / slot", (r2.x + 14, r2.y + 140), 14, MUTED)
        text(screen, "(rule d, from cost(a, b))", (r2.x + 14, r2.y + 160), 14, MUTED)
        v = self.view
        v.draw_base(screen)
        for pid, p in self.csp.by_id.items():
            val = self.assign.get(pid)
            col = VAN_COLS[val[0]] if val else (90, 90, 90)
            pygame.draw.circle(screen, col, v.xy(p.cell), 4)
        v.depot(screen, self.T.city.depot)


# =============================================================================== 4. risk
class RiskScene(Scene):
    """Task 3: the Bayesian network's P(delay) over a whole day in each weather, and the route
    that changes because of it (plain cost vs c * (1 + lambda * P(delay)))."""
    title = "Risk map (Task 3)"
    fps_base = 10.0
    K = 14                      # frames per slot

    def __init__(self):
        self.goal_i = 0
        self.view = None

    def keys(self):
        return [("T", "another trip (goal cell)"),
                ("", "red shading = P(delay); blue = plain route, red = risk-aware route")]

    def on_key(self, key):
        if key == pygame.K_t:
            self.goal_i += 1
            return True
        return False

    def prepare(self, seed):
        from tower.risk import WEATHER, corridor_of
        T = get_tower()
        self.T = T
        city = T.city
        if self.view is None:
            self.view = GridView(city.world)
            self.view.build(show_oneway=False)
        goals = [(7, 31)] + list(city.world.stops) + city.free_cells[::97]
        self.goal = tuple(goals[(self.goal_i + seed - 1) % len(goals)])
        P = T.project
        self.steps = []
        for wth in WEATHER:
            for s in range(P.horizon):
                m = np.asarray(T.riskmap.multiplier(wth, s), dtype=float)
                a = city.plan(city.depot, [self.goal])
                b = city.plan(city.depot, [self.goal], risk=m)
                pz = T.riskmap.p_by_corridor(wth, s)
                self.steps.append({"weather": wth, "slot": s, "pmap": T.riskmap.p_map(wth, s), "pz": pz,
                                   "plain": a.cells, "risk": b.cells,
                                   "plain_cost": city.path_cost(a.cells), "risk_cost": city.path_cost(b.cells),
                                   "plain_r": city.path_cost(a.cells, m), "risk_r": city.path_cost(b.cells, m),
                                   "corr_a": sorted({corridor_of(c, city.n) for c in a.cells}),
                                   "corr_b": sorted({corridor_of(c, city.n) for c in b.cells})})
        self._surf = {}

    def length(self):
        return len(self.steps) * self.K

    def _heat(self, k):
        if k not in self._surf:
            v = self.view
            surf = pygame.Surface(v.box.size, pygame.SRCALPHA)
            pm = self.steps[k]["pmap"]
            cs = v.cs
            for r in range(v.n):
                for c in range(v.n):
                    surf.fill((235, 40, 40, int(170 * pm[r][c])),
                              (int(c * cs), int(r * cs), int(math.ceil(cs)), int(math.ceil(cs))))
            self._surf[k] = surf
        return self._surf[k]

    def draw(self, screen, t):
        from tower.risk import CORRIDORS, rush_slots
        v = self.view
        P = self.T.project
        k = min(len(self.steps) - 1, int(t // self.K))
        f = (t % self.K) / self.K
        st = self.steps[k]
        v.draw_base(screen)
        if k > 0 and f < 0.4:                       # cross-fade from the previous slot
            prev = self._heat(k - 1).copy()
            prev.set_alpha(int(255 * (1 - f / 0.4)))
            screen.blit(prev, v.box.topleft)
            cur = self._heat(k).copy()
            cur.set_alpha(int(255 * f / 0.4))
            screen.blit(cur, v.box.topleft)
        else:
            screen.blit(self._heat(k), v.box.topleft)
        grow = min(1.0, f / 0.7)
        for cells, col in ((st["plain"], (40, 120, 255)), (st["risk"], (240, 30, 30))):
            n = max(2, int(len(cells) * grow))
            v.path(screen, cells[:n], col, 4)
        v.depot(screen, self.T.city.depot)
        v.star(screen, self.goal, (255, 140, 0), "goal")
        # ---- panel
        rush = st["slot"] in rush_slots(P.horizon)
        r = panel_box(screen, 64, 120)
        text(screen, f"weather: {st['weather'].upper()}", (r.x + 14, r.y + 12), 26, ACCENT, True)
        text(screen, f"slot {st['slot']}" + ("   RUSH HOUR" if rush else ""), (r.x + 14, r.y + 52), 22,
             WARN if rush else FG, True)
        text(screen, f"lambda = {P.risk_lambda}   cost' = cost x (1 + lambda x P(delay))", (r.x + 14, r.y + 88), 15, MUTED)
        r2 = panel_box(screen, 194, 250, "P(Delay | weather, rush hour, corridor)  - exact, pgmpy")
        for j, z in enumerate(CORRIDORS):
            p = st["pz"][z]
            y = r2.y + 44 + 38 * j
            text(screen, z, (r2.x + 14, y), 16, FG)
            bar(screen, (r2.x + 100, y + 4, r2.width - 260, 16), p, (235, 60, 60))
            text(screen, f"{p:.2f}", (r2.right - 150, y), 16, FG, True)
            text(screen, f"x{1 + P.risk_lambda * p:.2f}", (r2.right - 14, y), 16, MUTED, False, "topright")
        r3 = panel_box(screen, 454, 200, "Route depot -> goal")
        rows = [("", "plain (C1)", "risk-aware (C2)"),
                ("plain cost", f"{st['plain_cost']:.0f}", f"{st['risk_cost']:.0f}"),
                ("risk-aware cost", f"{st['plain_r']:.0f}", f"{st['risk_r']:.0f}"),
                ("corridors", ",".join(st["corr_a"]), ",".join(st["corr_b"]))]
        for j, (a, b, c) in enumerate(rows):
            y = r3.y + 40 + 32 * j
            text(screen, a, (r3.x + 14, y), 15, MUTED)
            text(screen, b, (r3.x + 170, y), 15, (110, 160, 255), j == 0)
            text(screen, c, (r3.x + 400, y), 15, (255, 110, 110), j == 0)
        same = st["plain"] == st["risk"]
        text(screen, "same route - risk is low or unavoidable here" if same else
             "the risk-aware route DETOURS around congested corridors",
             (r3.x + 14, r3.bottom - 30), 15, MUTED if same else GOOD, True)
        r4 = panel_box(screen, 664, 162, "Explaining away (exact inference)")
        bn = self.T.bn
        pa = bn.exact("Congestion", {"Delay": "yes"})["high"]
        pb = bn.exact("Congestion", {"Delay": "yes", "SensorOutage": "yes"})["high"]
        text(screen, f"P(congestion high | delay)                 = {pa:.2f}", (r4.x + 14, r4.y + 44), 16, FG)
        text(screen, f"P(congestion high | delay, sensor outage) = {pb:.2f}", (r4.x + 14, r4.y + 74), 16, FG)
        text(screen, "a sensor outage 'explains away' part of the delay", (r4.x + 14, r4.y + 112), 15, MUTED)


def all_scenes():
    return [DayScene(), ChaseScene(), ScheduleScene(), RiskScene()]
