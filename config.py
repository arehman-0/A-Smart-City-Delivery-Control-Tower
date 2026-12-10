"""Central configuration for the CS-370 OEL project.

Everything that can be changed live in the viva lives here:
  * team members (names + CMS IDs) and the stamp printed on every output,
  * the instance (regenerated from the CMS IDs with the instructor's script),
  * all tunable parameters and the CLI overrides that change them.

Example live changes (all scripts share the same flags):
    python run_all.py --slip 0.5
    python run_all.py --stop 3=10,12 --start 25,0
    python run_all.py --no-twist one_way_streets --depth 4
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

import oel_instance

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORT_DIR = os.path.join(ROOT, "report")

# --------------------------------------------------------------------------- team
MEMBERS = [
    ("Abdul Rehman", "00000458128"),
    ("Mushaf Ali Measum", "00000457172"),
    ("Sibas Ayyub Khan", "00000462562"),
]
CMS_IDS = [cms for _, cms in MEMBERS]


def stamp() -> str:
    """The mandatory one-line stamp (full names + CMS IDs) from the instructor script."""
    return oel_instance.stamp(MEMBERS)


# Twist names. The first two come from the instance; the third is our group's twist.
TWIST_TUNNELS = "teleport_tunnels"
TWIST_ONEWAY = "one_way_streets"
TWIST_CAPACITY = "van_capacity"          # our own (third) twist


@dataclass
class Settings:
    """All parameters. `None` means "use the value from the generated instance"."""
    # ---- instance-level overrides (live viva changes)
    slip_probability: float | None = None
    rival_depth: int | None = None
    start: tuple | None = None
    stop_overrides: dict = field(default_factory=dict)     # 1-based stop id -> (r, c)
    twists_enabled: dict = field(default_factory=lambda: {
        TWIST_TUNNELS: True, TWIST_ONEWAY: True, TWIST_CAPACITY: True})
    # ---- twist parameters (generated deterministically from the instance hash)
    capacity: int = 3                 # third twist: van carries at most 3 parcels
    n_tunnels: int = 3                # teleport tunnel pairs
    tunnel_cost: int = 4              # cost of one teleport
    n_oneway_segments: int = 12       # one-way street segments
    # ---- rival / game (Part C)
    rival_sense_radius: int = 7       # chaser starts chasing inside this radius
    rival_uses_tunnels: bool = False  # tunnels are too narrow for the rival vehicle
    game_window: int = 9              # reduced game: (W x W) window around our agent
    engage_radius: int = 6            # agent switches to Alpha-Beta inside this radius
    agent_depth: int = 4              # our Alpha-Beta depth in plies
    max_steps_factor: float = 3.0     # draw if steps > factor * planned steps
    patience: int = 12                # stalemate breaker: engaged turns without progress ...
    boldness: float = 3.0             # ... before the progress weight is multiplied by this
    # ---- experiments
    n_scenarios: int = 30
    n_games: int = 100
    # ---- LLM (Part D)
    llm_model: str = "qwen3.5:9b"
    llm_compare_model: str = "qwen3.5:4b"
    llm_url: str = "http://localhost:11434"

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str, indent=2)


def load_instance():
    """Regenerate the instance from the three CMS IDs (exactly what the instructor does)."""
    inst, grid = oel_instance.make_instance(CMS_IDS)
    return inst, np.asarray(grid, dtype=np.int64)


def add_cli_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = p.add_argument_group("live instance overrides")
    g.add_argument("--slip", type=float, help="slip probability (default: instance value)")
    g.add_argument("--depth", type=int, help="rival search depth (default: instance value)")
    g.add_argument("--start", type=str, help="depot / start cell 'r,c'")
    g.add_argument("--stop", action="append", default=[],
                   help="move a stop: 'ID=r,c' (1-based id). Repeatable.")
    g.add_argument("--no-twist", action="append", default=[],
                   choices=[TWIST_TUNNELS, TWIST_ONEWAY, TWIST_CAPACITY],
                   help="disable a twist. Repeatable.")
    g.add_argument("--capacity", type=int, help="van capacity (third twist)")
    g.add_argument("--tunnel-cost", type=int, help="cost of one teleport")
    g.add_argument("--agent-depth", type=int, help="our Alpha-Beta depth")
    g.add_argument("--scenarios", type=int, help="scenarios per configuration")
    g.add_argument("--games", type=int, help="games per configuration")
    g.add_argument("--model", type=str, help="Ollama model for the dispatcher")
    return p


def _cell(s: str) -> tuple:
    r, c = (int(x) for x in s.replace("(", "").replace(")", "").split(","))
    return (r, c)


def settings_from_args(args) -> Settings:
    s = Settings()
    if getattr(args, "slip", None) is not None:
        s.slip_probability = args.slip
    if getattr(args, "depth", None) is not None:
        s.rival_depth = args.depth
    if getattr(args, "start", None):
        s.start = _cell(args.start)
    for item in getattr(args, "stop", []) or []:
        sid, cell = item.split("=")
        s.stop_overrides[int(sid)] = _cell(cell)
    for t in getattr(args, "no_twist", []) or []:
        s.twists_enabled[t] = False
    if getattr(args, "capacity", None) is not None:
        s.capacity = args.capacity
    if getattr(args, "tunnel_cost", None) is not None:
        s.tunnel_cost = args.tunnel_cost
    if getattr(args, "agent_depth", None) is not None:
        s.agent_depth = args.agent_depth
    if getattr(args, "scenarios", None) is not None:
        s.n_scenarios = args.scenarios
    if getattr(args, "games", None) is not None:
        s.n_games = args.games
    if getattr(args, "model", None):
        s.llm_model = args.model
    return s


def experiment_seed(tag: str = "") -> int:
    """Seed derived from the CMS IDs (plus a tag) -> reproducible, group-specific scenarios."""
    import hashlib
    key = "|".join(sorted(CMS_IDS)) + "#" + tag
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
