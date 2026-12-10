"""Project configuration: the semester-project instance and every live-changeable parameter.

The instance is regenerated from the three CMS IDs with the instructor's script, exactly as
    python new_instance.py --project 00000458128 00000457172 00000462562
(running that script WITHOUT the IDs hashes the empty string -> instance e3b0c442, which is
NOT ours).

Live viva changes (all project scripts share these flags), e.g.
    python run_all.py --project --quick --fleet 3 --capacity 4 --lambda 1.0
    python run_all.py --project --quick --event 4:road_closure:2 --parcels 45
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

import new_instance
from config import CMS_IDS, MEMBERS, ROOT, Settings, stamp  # noqa: F401  (stamp re-exported)

PROJECT_RESULTS = os.path.join(ROOT, "results_project")
PROJECT_REPORT = os.path.join(ROOT, "report_project")
DISRUPTION_TYPES = list(new_instance.DISRUPTIONS)


def load_project_instance():
    """(oel_instance, grid, project_extension) regenerated from the CMS IDs."""
    inst, grid = new_instance.make_instance(CMS_IDS)
    ext = new_instance.make_project_extension(CMS_IDS)
    return inst, np.asarray(grid, dtype=np.int64), ext


@dataclass
class ProjectSettings:
    """Project parameters.  `None` = take the value from the generated instance."""
    # ---- instance overrides (the instructor may change one of these in the viva)
    fleet_size: int | None = None
    vehicle_capacity: int | None = None
    parcels_per_day: int | None = None
    stress_test_parcels: int | None = None
    horizon_slots: int | None = None
    time_window_width_slots: int | None = None
    charging_bays: int | None = None
    risk_lambda: float | None = None
    disruptions: list | None = None          # list of {"slot","type","target"}
    # ---- model parameters (ours)
    slot_length: float = 500.0               # cost units per time slot (1 unit ~ 7.2 s -> 1 h)
    trip_slack: float = 0.85                 # rule (d): a trip may use 85 % of a slot (traffic margin)
    special_share: float = 0.20              # share of special-class parcels (hazmat + fragile)
    battery_capacity: float = 1500.0         # cost units per charge -> K = 3 slots of driving
    game_window: int = 7                     # Task 1 reduced board (7 x 7)
    agent_depth: int = 4                     # our van's Alpha-Beta depth (plies)
    engage_radius: int = 5                   # van switches to Alpha-Beta inside this radius
    rival_sense_radius: int = 7              # chaser starts chasing inside this radius
    intercept_penalty: float = 60.0          # cost units lost when a chaser catches a van
    swarm_mode: str = "chasers"              # rival_swarm: k chasers (decided with the team)
    # ---- experiments
    n_days: int = 30                         # simulated days per configuration (Task 4)
    n_games: int = 100                       # Task 1 games
    bn_days: int = 3000                      # Task 3 simulator runs (>= 2000)
    csp_seeds: int = 10                      # repeated CSP runs for CIs
    # ---- LLM
    llm_model: str = "qwen3.5:9b"
    llm_compare_model: str = "qwen3.5:4b"
    llm_url: str = "http://localhost:11434"
    # ---- OEL-level overrides (passed to the OEL World)
    oel: Settings = field(default_factory=Settings)

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, default=str, indent=2)


@dataclass
class Project:
    """The resolved project instance (instance values + overrides)."""
    inst: dict
    grid: np.ndarray
    ext: dict
    settings: ProjectSettings
    fleet_size: int = 0
    capacity: int = 0
    capabilities: list = field(default_factory=list)
    special_classes: list = field(default_factory=list)
    parcels_per_day: int = 0
    stress_parcels: int = 0
    horizon: int = 0
    window_width: int = 0
    bays: int = 0
    bn_extra: list = field(default_factory=list)
    risk_lambda: float = 0.0
    disruptions: list = field(default_factory=list)

    def describe(self) -> dict:
        return {"instance_id": self.inst["instance_id"], "fleet_size": self.fleet_size,
                "vehicle_capacity": self.capacity, "vehicle_capabilities": self.capabilities,
                "special_parcel_classes": self.special_classes,
                "parcels_per_day": self.parcels_per_day, "stress_test_parcels": self.stress_parcels,
                "horizon_slots": self.horizon, "time_window_width_slots": self.window_width,
                "charging_bays": self.bays, "bn_extra_causes": self.bn_extra,
                "risk_lambda": self.risk_lambda, "disruptions": self.disruptions,
                "slot_length": self.settings.slot_length}


def resolve(settings: ProjectSettings | None = None) -> Project:
    s = settings or ProjectSettings()
    inst, grid, ext = load_project_instance()
    pick = lambda v, k: ext[k] if v is None else v  # noqa: E731
    fleet = int(pick(s.fleet_size, "fleet_size"))
    caps = copy.deepcopy(ext["vehicle_capabilities"])
    if fleet > len(caps):        # extra vehicles (live change): cycle the capability pattern
        caps += [list(caps[i % len(caps)]) for i in range(fleet - len(caps))]
    caps = caps[:fleet]
    for c in ext["special_parcel_classes"]:          # keep every class servable
        if not any(c in v for v in caps):
            caps[-1].append(c)
    events = copy.deepcopy(s.disruptions if s.disruptions is not None else ext["disruptions"])
    for e in events:
        if e["type"] == "vehicle_breakdown" and e["target"] >= fleet:
            e["target"] = fleet - 1
    return Project(inst=inst, grid=grid, ext=ext, settings=s, fleet_size=fleet,
                   capacity=int(pick(s.vehicle_capacity, "vehicle_capacity")),
                   capabilities=caps, special_classes=list(ext["special_parcel_classes"]),
                   parcels_per_day=int(pick(s.parcels_per_day, "parcels_per_day")),
                   stress_parcels=int(pick(s.stress_test_parcels, "stress_test_parcels")),
                   horizon=int(pick(s.horizon_slots, "horizon_slots")),
                   window_width=int(pick(s.time_window_width_slots, "time_window_width_slots")),
                   bays=int(pick(s.charging_bays, "charging_bays")),
                   bn_extra=list(ext["bn_extra_causes"]),
                   risk_lambda=float(pick(s.risk_lambda, "risk_lambda")),
                   disruptions=sorted(events, key=lambda e: e["slot"]))


# ----------------------------------------------------------------------------- CLI
def add_project_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = p.add_argument_group("project instance overrides (live viva change)")
    g.add_argument("--fleet", type=int, help="number of vehicles")
    g.add_argument("--capacity", type=int, help="vehicle capacity (parcels)")
    g.add_argument("--parcels", type=int, help="parcels per day")
    g.add_argument("--stress", type=int, help="parcels in the stress-test instance")
    g.add_argument("--slots", type=int, help="time slots per day (horizon)")
    g.add_argument("--window", type=int, help="time-window width in slots")
    g.add_argument("--bays", type=int, help="charging bays = vans that may use the depot per slot")
    g.add_argument("--lambda", dest="risk_lambda", type=float, help="risk factor lambda")
    g.add_argument("--event", action="append", default=None,
                   help="replace the disruptions: 'slot:type:target' (repeatable), "
                        f"type in {DISRUPTION_TYPES}; '--event none' removes them all")
    g.add_argument("--slot-length", type=float, help="cost units per slot")
    g.add_argument("--days", type=int, help="simulated days per configuration")
    g.add_argument("--games", type=int, help="Task 1 games")
    g.add_argument("--slip", type=float, help="slip probability (default: instance value)")
    g.add_argument("--depth", type=int, help="rival search depth (default: instance value)")
    g.add_argument("--agent-depth", type=int, help="our Alpha-Beta depth")
    g.add_argument("--model", type=str, help="Ollama model for the dispatcher")
    return p


def settings_from_args(args) -> ProjectSettings:
    s = ProjectSettings()
    for attr, key in [("fleet", "fleet_size"), ("capacity", "vehicle_capacity"),
                      ("parcels", "parcels_per_day"), ("stress", "stress_test_parcels"),
                      ("slots", "horizon_slots"), ("window", "time_window_width_slots"),
                      ("bays", "charging_bays"), ("risk_lambda", "risk_lambda"),
                      ("slot_length", "slot_length"), ("days", "n_days"), ("games", "n_games"),
                      ("agent_depth", "agent_depth"), ("model", "llm_model")]:
        v = getattr(args, attr, None)
        if v is not None:
            setattr(s, key, v)
    ev = getattr(args, "event", None)
    if ev:
        if ev == ["none"]:
            s.disruptions = []
        else:
            out = []
            for item in ev:
                slot, kind, target = item.split(":")
                if kind not in DISRUPTION_TYPES:
                    raise SystemExit(f"unknown disruption type {kind}; use one of {DISRUPTION_TYPES}")
                out.append({"slot": int(slot), "type": kind, "target": int(target)})
            s.disruptions = out
    if getattr(args, "slip", None) is not None:
        s.oel.slip_probability = args.slip
    if getattr(args, "depth", None) is not None:
        s.oel.rival_depth = args.depth
    return s


def experiment_seed(tag: str = "") -> int:
    import hashlib
    key = "|".join(sorted(CMS_IDS)) + "#project#" + tag
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
