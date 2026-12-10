"""Seeded daily parcels (and the stress-test instance).

Parcel = destination cell, class (standard / one of the instance's special classes) and a
time window [earliest, latest] of `window_width` slots.  Parcels 1..6 of every day go to the
six named OEL delivery stops ("stop 1" .. "stop 6"), so the dispatcher can talk about them;
the rest go to random reachable cells.  Every destination is checked with cost(): the
depot -> parcel -> depot round trip must fit in one slot (otherwise no schedule could
ever serve it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tower.pconfig import experiment_seed


@dataclass
class Parcel:
    pid: int
    cell: tuple
    cls: str
    earliest: int
    latest: int
    name: str = ""
    rush: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def window(self):
        return (self.earliest, self.latest)

    def as_dict(self):
        return {"id": self.pid, "name": self.name, "cell": list(self.cell), "class": self.cls,
                "window": [self.earliest, self.latest], "rush": self.rush}


def feasible_cells(city, slot_length):
    """Free cells whose depot round trip fits in one trip (rule d, with a 5 % margin)."""
    key = ("feasible", slot_length)
    cached = getattr(city, "_feasible", {}).get(key)
    if cached is not None:
        return cached
    d_back = city.dist_to(city.depot)
    d_out = city.dist_from(city.depot)
    out = []
    for c in city.free_cells:
        i = city.world.idx(c)
        rt = d_out[i] + d_back[i]
        if c != city.depot and np.isfinite(rt) and rt <= 0.95 * slot_length:
            out.append(c)
    if not hasattr(city, "_feasible"):
        city._feasible = {}
    city._feasible[key] = out
    return out


def _class_for(rng, project):
    if rng.random() < project.settings.special_share and project.special_classes:
        return str(project.special_classes[int(rng.integers(len(project.special_classes)))])
    return "standard"


def make_parcels(project, city, n, seed_tag, named_stops=True, first_id=1, slot_from=0):
    rng = np.random.default_rng(experiment_seed(seed_tag))
    H, w = project.horizon, project.window_width
    cells = feasible_cells(city, project.settings.slot_length * project.settings.trip_slack)
    stops = list(city.world.stops) if named_stops else []
    out = []
    for k in range(n):
        if k < len(stops) and stops[k] in cells:
            cell, name = stops[k], f"stop {k + 1}"
        else:
            cell = cells[int(rng.integers(len(cells)))]
            name = f"parcel {first_id + k}"
        e = int(rng.integers(slot_from, max(slot_from, H - w) + 1))
        out.append(Parcel(first_id + k, tuple(cell), _class_for(rng, project), e,
                          min(H - 1, e + w - 1), name))
    return out


def daily_parcels(project, city, day: int = 0):
    return make_parcels(project, city, project.parcels_per_day, f"day{day}")


def stress_parcels(project, city):
    return make_parcels(project, city, project.stress_parcels, "stress", named_stops=False)


def rush_parcels(project, city, k, slot, day, first_id):
    """`rush_parcel` disruption: k new urgent parcels whose window starts now."""
    rng = np.random.default_rng(experiment_seed(f"rush{day}-{slot}"))
    cells = feasible_cells(city, project.settings.slot_length * project.settings.trip_slack)
    out = []
    for j in range(k):
        cell = cells[int(rng.integers(len(cells)))]
        out.append(Parcel(first_id + j, tuple(cell), _class_for(rng, project), slot,
                          min(project.horizon - 1, slot + project.window_width - 1),
                          f"rush {first_id + j}", rush=True))
    return out
