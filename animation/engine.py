"""Animation engine (pygame): window, scene tabs, playback controls, HUD, grid renderer, GIF export.

Every scene implements:
    title                       tab label
    prepare(seed)               compute the episode to play (may be slow; runs in a worker thread)
    length()                    number of frames
    draw(screen, t)             draw frame t (float: the fractional part is used for smooth motion)
    keys()                      [(key label, description)] shown in the help overlay
    on_key(key) -> bool         scene-specific keys; return True if the episode must be recomputed

Global controls: SPACE play/pause, LEFT/RIGHT step, UP/DOWN speed, HOME restart, R new seed,
1-9 switch scene, G record GIF, P screenshot, H help, ESC quit.
"""
from __future__ import annotations

import math
import os
import threading
import time

import numpy as np
import pygame

from config import stamp

W, H = 1440, 880
MAP_BOX = pygame.Rect(16, 64, 760, 760)        # where the city map is drawn
PANEL_X = 796                                  # right-hand info panel

BG = (18, 22, 30)
PANEL = (28, 34, 46)
FG = (230, 234, 240)
MUTED = (150, 158, 172)
ACCENT = (86, 156, 255)
GOOD = (64, 200, 120)
WARN = (255, 170, 60)
BAD = (240, 80, 80)
TERRAIN = [(196, 196, 196), (150, 200, 120), (160, 125, 80), (110, 160, 220)]   # road grass mud ford
BLOCKED = (40, 42, 48)
TUNNEL_COLS = [(230, 60, 60), (170, 90, 220), (255, 140, 0), (40, 200, 200), (255, 105, 180)]
VAN_COLS = [(64, 160, 255), (255, 200, 40), (90, 220, 140), (255, 110, 200), (180, 140, 255),
            (120, 230, 230)]

_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        name = pygame.font.match_font("segoeui,arial,helvetica", bold=bold)
        _fonts[key] = pygame.font.Font(name, size)
    return _fonts[key]


def text(surf, s, pos, size=16, color=FG, bold=False, anchor="topleft"):
    img = font(size, bold).render(str(s), True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def lerp(a, b, f):
    return a + (b - a) * f


def lerp_cell(c0, c1, f):
    """Smooth move between two cells; teleports and jumps snap halfway instead of sliding."""
    if c0 is None:
        return c1
    if c1 is None:
        return c0
    if abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) > 1:
        return c0 if f < 0.5 else c1
    return (lerp(c0[0], c1[0], f), lerp(c0[1], c1[1], f))


def bar(surf, rect, frac, color, bg=(55, 62, 78)):
    pygame.draw.rect(surf, bg, rect, border_radius=4)
    r = pygame.Rect(rect)
    r.width = max(0, int(rect[2] * max(0.0, min(1.0, frac))))
    if r.width:
        pygame.draw.rect(surf, color, r, border_radius=4)


class GridView:
    """Draws the city (terrain, one-way arrows, tunnels, depot, stops) into a rectangle."""

    def __init__(self, world, box=MAP_BOX):
        self.w = world
        self.n = world.n
        self.box = pygame.Rect(box)
        self.cs = min(self.box.width, self.box.height) / self.n
        self.base = None

    def xy(self, cell):
        r, c = cell
        return (self.box.x + (c + 0.5) * self.cs, self.box.y + (r + 0.5) * self.cs)

    def rect(self, cell):
        r, c = cell
        return pygame.Rect(int(self.box.x + c * self.cs), int(self.box.y + r * self.cs),
                           int(math.ceil(self.cs)), int(math.ceil(self.cs)))

    def build(self, show_oneway=True, show_tunnels=True):
        w, cs = self.w, self.cs
        surf = pygame.Surface((self.box.width, self.box.height))
        surf.fill(BG)
        for r in range(self.n):
            for c in range(self.n):
                v = int(w.grid[r, c])
                col = BLOCKED if v < 0 else TERRAIN[v]
                pygame.draw.rect(surf, col, (int(c * cs), int(r * cs), int(math.ceil(cs)), int(math.ceil(cs))))
        if show_oneway and getattr(w, "oneway", None) is not None:
            dirs = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}
            for r, c in zip(*np.nonzero(w.oneway >= 0)):
                d = dirs[int(w.oneway[r, c])]
                cx, cy = (c + 0.5) * cs, (r + 0.5) * cs
                tip = (cx + d[1] * cs * 0.32, cy + d[0] * cs * 0.32)
                left = (cx - d[1] * cs * 0.2 - d[0] * cs * 0.2, cy - d[0] * cs * 0.2 + d[1] * cs * 0.2)
                right = (cx - d[1] * cs * 0.2 + d[0] * cs * 0.2, cy - d[0] * cs * 0.2 - d[1] * cs * 0.2)
                pygame.draw.polygon(surf, (35, 55, 110), [tip, left, right])
        if show_tunnels:
            for k, (a, b) in enumerate(w.tunnels):
                col = TUNNEL_COLS[k % len(TUNNEL_COLS)]
                pa = ((a[1] + 0.5) * cs, (a[0] + 0.5) * cs)
                pb = ((b[1] + 0.5) * cs, (b[0] + 0.5) * cs)
                _dashed(surf, col, pa, pb)
                for p in (pa, pb):
                    pygame.draw.circle(surf, col, p, cs * 0.45, 3)
        self.base = surf
        return surf

    def draw_base(self, screen):
        if self.base is None:
            self.build()
        screen.blit(self.base, self.box.topleft)

    def overlay(self, screen, values, cmap=(240, 60, 60), alpha=110):
        """Semi-transparent heat overlay; values in [0, 1] of shape (n, n)."""
        ov = pygame.Surface((self.box.width, self.box.height), pygame.SRCALPHA)
        cs = self.cs
        for r in range(self.n):
            for c in range(self.n):
                v = float(values[r][c])
                if v > 0.01:
                    ov.fill((*cmap, int(alpha * min(1.0, v))),
                            (int(c * cs), int(r * cs), int(math.ceil(cs)), int(math.ceil(cs))))
        screen.blit(ov, self.box.topleft)

    def depot(self, screen, cell):
        rr = self.rect(cell).inflate(4, 4)
        pygame.draw.rect(screen, (255, 215, 0), rr, border_radius=3)
        pygame.draw.rect(screen, (0, 0, 0), rr, 2, border_radius=3)
        text(screen, "D", rr.center, 13, (0, 0, 0), True, "center")

    def star(self, screen, cell, color, label=None, size=None):
        x, y = self.xy(cell)
        R = size or self.cs * 0.75
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = R if i % 2 == 0 else R * 0.45
            pts.append((x + rad * math.cos(ang), y + rad * math.sin(ang)))
        pygame.draw.polygon(screen, color, pts)
        pygame.draw.polygon(screen, (0, 0, 0), pts, 1)
        if label is not None:
            text(screen, label, (x + R * 0.7, y - R * 1.1), 13, (0, 0, 0), True)

    def path(self, screen, cells, color, width=3):
        if not cells or len(cells) < 2:
            return
        seg = [self.xy(cells[0])]
        for a, b in zip(cells[:-1], cells[1:]):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1:            # teleport
                if len(seg) > 1:
                    pygame.draw.lines(screen, color, False, seg, width)
                _dashed(screen, color, self.xy(a), self.xy(b), width=1)
                seg = [self.xy(b)]
            else:
                seg.append(self.xy(b))
        if len(seg) > 1:
            pygame.draw.lines(screen, color, False, seg, width)

    def agent(self, screen, cellf, color, label=None, radius=None, ring=None):
        x = self.box.x + (cellf[1] + 0.5) * self.cs
        y = self.box.y + (cellf[0] + 0.5) * self.cs
        R = radius or self.cs * 0.62
        if ring:
            pygame.draw.circle(screen, ring, (x, y), R + 5, 2)
        pygame.draw.circle(screen, color, (x, y), R)
        pygame.draw.circle(screen, (255, 255, 255), (x, y), R, 2)
        if label:
            text(screen, label, (x, y), 12, (0, 0, 0), True, "center")
        return x, y

    def rival(self, screen, cellf, color=(20, 20, 20)):
        x = self.box.x + (cellf[1] + 0.5) * self.cs
        y = self.box.y + (cellf[0] + 0.5) * self.cs
        R = self.cs * 0.62
        pygame.draw.circle(screen, (240, 70, 70), (x, y), R + 2)
        pygame.draw.line(screen, color, (x - R * 0.6, y - R * 0.6), (x + R * 0.6, y + R * 0.6), 4)
        pygame.draw.line(screen, color, (x - R * 0.6, y + R * 0.6), (x + R * 0.6, y - R * 0.6), 4)
        return x, y


def _dashed(surf, color, a, b, width=2, dash=6):
    ax, ay = a
    bx, by = b
    d = math.hypot(bx - ax, by - ay)
    if d < 1:
        return
    n = int(d // dash)
    for i in range(0, n, 2):
        p = (ax + (bx - ax) * i / n, ay + (by - ay) * i / n)
        q = (ax + (bx - ax) * min(n, i + 1) / n, ay + (by - ay) * min(n, i + 1) / n)
        pygame.draw.line(surf, color, p, q, width)


class Scene:
    title = "scene"
    fps_base = 12.0          # frames advanced per second at speed 1x

    def prepare(self, seed):
        raise NotImplementedError

    def length(self):
        return 1

    def draw(self, screen, t):
        raise NotImplementedError

    def keys(self):
        return []

    def on_key(self, key):
        return False


class App:
    def __init__(self, scenes, title, gif_dir):
        self.scenes = scenes
        self.title = title
        self.gif_dir = gif_dir
        self.idx = 0
        self.seed = 1
        self.t = 0.0
        self.speed = 1.0
        self.playing = True
        self.help = False
        self.recording = None
        self.busy = False
        self.ready = {}
        self.status = ""

    # ------------------------------------------------------------------ preparation (threaded)
    def _prepare(self, i):
        self.busy = True
        self.ready[i] = False
        sc = self.scenes[i]

        def work():
            try:
                sc.prepare(self.seed)
                self.ready[i] = True
            except Exception as e:  # keep the window alive and show the error
                import traceback
                traceback.print_exc()
                self.status = f"error: {e}"
            self.busy = False
        threading.Thread(target=work, daemon=True).start()
        self.t = 0.0

    # ------------------------------------------------------------------ drawing
    def _chrome(self, screen):
        pygame.draw.rect(screen, PANEL, (0, 0, W, 52))
        text(screen, self.title, (16, 8), 20, FG, True)
        x = 16
        for i, sc in enumerate(self.scenes):
            lab = f"{i + 1}  {sc.title}"
            img = font(15, i == self.idx).render(lab, True, (0, 0, 0) if i == self.idx else MUTED)
            r = pygame.Rect(x, 32, img.get_width() + 18, 20)
            if i == self.idx:
                pygame.draw.rect(screen, ACCENT, r, border_radius=6)
            screen.blit(img, (x + 9, 32))
            x = r.right + 8
        sc = self.scenes[self.idx]
        n = max(1, sc.length()) if self.ready.get(self.idx) else 1
        info = (f"{'PLAY' if self.playing else 'PAUSE'}  speed x{self.speed:g}  frame "
                f"{int(self.t) + 1}/{n}  seed {self.seed}")
        text(screen, info, (W - 16, 10), 15, MUTED, anchor="topright")
        bar(screen, (W - 330, 34, 314, 8), (self.t + 1) / n, ACCENT)
        if self.recording is not None:
            pygame.draw.circle(screen, BAD, (W - 350, 38), 7)
            text(screen, f"REC {len(self.recording)}", (W - 362, 30), 14, BAD, True, "topright")
        # mandatory identification stamp on every screen
        pygame.draw.rect(screen, PANEL, (0, H - 26, W, 26))
        text(screen, stamp(), (W // 2, H - 13), 14, FG, False, "center")
        text(screen, "H = help", (W - 12, H - 13), 13, MUTED, anchor="midright")
        if self.status:
            text(screen, self.status, (12, H - 13), 13, WARN, anchor="midleft")

    def _help(self, screen):
        sc = self.scenes[self.idx]
        rows = [("SPACE", "play / pause"), ("LEFT / RIGHT", "step one frame"),
                ("UP / DOWN", "faster / slower"), ("HOME", "back to the start"),
                ("R", "new random episode (new seed)"), ("1-9", "switch scene"),
                ("G", "start / stop recording a GIF"), ("P", "save a screenshot (PNG)"),
                ("H", "show / hide this help"), ("ESC", "quit")] + list(sc.keys())
        box = pygame.Rect(W // 2 - 300, 110, 600, 50 + 26 * len(rows))
        s = pygame.Surface(box.size, pygame.SRCALPHA)
        s.fill((10, 12, 18, 235))
        screen.blit(s, box.topleft)
        pygame.draw.rect(screen, ACCENT, box, 2, border_radius=8)
        text(screen, f"Controls - {sc.title}", (box.x + 20, box.y + 12), 20, FG, True)
        for i, (k, d) in enumerate(rows):
            y = box.y + 48 + 26 * i
            text(screen, k, (box.x + 24, y), 16, ACCENT, True)
            text(screen, d, (box.x + 190, y), 16, FG)

    def _busy(self, screen):
        s = pygame.Surface((W, H), pygame.SRCALPHA)
        s.fill((0, 0, 0, 150))
        screen.blit(s, (0, 0))
        dots = "." * (1 + int(time.time() * 3) % 3)
        text(screen, f"computing the episode{dots}", (W // 2, H // 2), 26, FG, True, "center")

    # ------------------------------------------------------------------ main loop
    def run(self, size=(W, H)):
        pygame.init()
        pygame.display.set_caption(self.title)
        screen = pygame.display.set_mode(size)
        clock = pygame.time.Clock()
        self._prepare(self.idx)
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            sc = self.scenes[self.idx]
            ready = bool(self.ready.get(self.idx)) and not self.busy
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k == pygame.K_ESCAPE:
                        running = False
                    elif k == pygame.K_SPACE:
                        self.playing = not self.playing
                    elif k == pygame.K_RIGHT and ready:
                        self.playing = False
                        self.t = min(sc.length() - 1, int(self.t) + 1)
                    elif k == pygame.K_LEFT:
                        self.playing = False
                        self.t = max(0, int(self.t) - 1)
                    elif k == pygame.K_UP:
                        self.speed = min(64, self.speed * 2)
                    elif k == pygame.K_DOWN:
                        self.speed = max(0.125, self.speed / 2)
                    elif k == pygame.K_HOME:
                        self.t = 0.0
                    elif k == pygame.K_r and not self.busy:
                        self.seed += 1
                        self._prepare(self.idx)
                    elif k == pygame.K_h:
                        self.help = not self.help
                    elif k == pygame.K_p:
                        self._screenshot(screen)
                    elif k == pygame.K_g:
                        self._toggle_gif()
                    elif pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < len(self.scenes):
                        if self.busy:
                            self.status = "still computing - wait a moment"
                            continue
                        self.idx = k - pygame.K_1
                        if not self.ready.get(self.idx):
                            self._prepare(self.idx)
                        self.t = 0.0
                        break
                    elif ready and sc.on_key(k):
                        self._prepare(self.idx)
            sc = self.scenes[self.idx]
            ok = self.ready.get(self.idx) and not self.busy
            if ok and self.playing:
                self.t = min(sc.length() - 1, self.t + dt * sc.fps_base * self.speed)
            screen.fill(BG)
            if ok:
                sc.draw(screen, self.t)
            self._chrome(screen)
            if self.busy:
                self._busy(screen)
            if self.help:
                self._help(screen)
            if self.recording is not None and ok and self.playing:
                self.recording.append(pygame.image.tobytes(screen, "RGB"))
                if len(self.recording) >= 600:
                    self._toggle_gif()
            pygame.display.flip()
        pygame.quit()
        _fonts.clear()

    def _screenshot(self, screen):
        os.makedirs(self.gif_dir, exist_ok=True)
        name = self.scenes[self.idx].title.lower().replace(" ", "_")
        path = os.path.join(self.gif_dir, f"anim_{name}_{int(time.time())}.png")
        pygame.image.save(screen, path)
        self.status = f"saved {path}"

    def _toggle_gif(self):
        if self.recording is None:
            self.recording = []
            self.status = "recording GIF (press G again to stop)"
            return
        frames, self.recording = self.recording, None
        name = self.scenes[self.idx].title.lower().replace(" ", "_")
        path = os.path.join(self.gif_dir, f"anim_{name}_{int(time.time())}.gif")
        save_gif([(f, (W, H)) for f in frames[::2]], path, fps=15)
        self.status = f"saved {path}"


def save_gif(frames, path, fps=15, scale=0.55):
    """frames = [(rgb bytes, (w, h))]  ->  an optimised GIF."""
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imgs = []
    for raw, size in frames:
        im = Image.frombytes("RGB", size, raw)
        if scale != 1:
            im = im.resize((int(size[0] * scale), int(size[1] * scale)), Image.LANCZOS)
        imgs.append(im.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    if imgs:
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0,
                     optimize=True)
    return path


def render_gif(scene, path, seed=1, n_frames=180, step=None, start=0.0, fps=15, scale=0.55,
               title="", size=(W, H)):
    """Headless: prepare a scene and write n_frames of it to a GIF (used by `--gif`)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    screen = pygame.display.set_mode(size)
    scene.prepare(seed)
    L = scene.length()
    step = step or max(0.05, (L - 1 - start) / max(1, n_frames - 1))
    app = App([scene], title, os.path.dirname(path))
    frames = []
    t = start
    for _ in range(n_frames):
        screen.fill(BG)
        scene.draw(screen, min(L - 1, t))
        app.t = min(L - 1, t)
        app._chrome(screen)
        frames.append((pygame.image.tobytes(screen, "RGB"), size))
        t += step
    hold = frames[-1]
    frames += [hold] * int(fps * 1.5)          # pause on the last frame
    save_gif(frames, path, fps=fps, scale=scale)
    pygame.quit()
    _fonts.clear()                  # fonts die with pygame.quit(); rebuild them next time
    return path
