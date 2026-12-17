"""Semester project live animation (pygame): Smart City Delivery Control Tower.

    python animate.py                       # open the animation window (all scenes)
    python animate.py --scene day           # start on one scene: day | chase | schedule | risk
    python animate.py --gif                 # render a short GIF of every scene (headless)

Controls: SPACE play/pause, LEFT/RIGHT step, UP/DOWN speed, R new episode, 1-4 switch scene,
G record GIF, P screenshot, H help, ESC quit.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SCENES = ["day", "chase", "schedule", "risk"]
GIF_DIR = os.path.join(ROOT, "results_project", "animations")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", choices=SCENES, default="day")
    p.add_argument("--gif", action="store_true", help="render GIFs headless instead of opening a window")
    p.add_argument("--frames", type=int, default=160, help="frames per GIF")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.gif:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    from animation.engine import App, render_gif
    from animation.project_scenes import all_scenes
    scenes = all_scenes()
    title = "CS-370 Semester Project - Smart City Delivery Control Tower (live animation)"
    if args.gif:
        for name, sc in zip(SCENES, scenes):
            path = render_gif(sc, os.path.join(GIF_DIR, f"project_{name}.gif"), seed=args.seed,
                              n_frames=args.frames, title=title)
            print(f"[gif] {path}")
        return
    app = App(scenes, title, GIF_DIR)
    app.idx = SCENES.index(args.scene)
    app.run()


if __name__ == "__main__":
    main()
