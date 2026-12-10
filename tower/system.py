"""The control tower: one object that holds every part of the system.

    tower = ControlTower()              # instance from the CMS IDs (+ live overrides)
    tower.city.plan(start, goals)       # OEL planner (core API)
    tower.city.cost(a, b)
    tower.bn / tower.riskmap            # Task 3
    DaySim(tower, day, "C2").run()      # Task 4
"""
from __future__ import annotations

import json
import os

from tower.core import build_city
from tower.pconfig import PROJECT_RESULTS, ProjectSettings, experiment_seed, resolve
from tower.risk import DelayBN, RiskMap, simulate_records
from tower.rival import Weights

TUNED_PATH = os.path.join(PROJECT_RESULTS, "tuned_weights.json")


class ControlTower:
    def __init__(self, settings: ProjectSettings | None = None, bn_days: int | None = None,
                 fit_bn: bool = True):
        self.settings = settings or ProjectSettings()
        self.project = resolve(self.settings)
        self.city = build_city(self.project)
        self.weights = load_weights()
        self.bn = None
        self.riskmap = None
        self.records = None
        if fit_bn:
            self.fit_bn(bn_days or self.settings.bn_days)

    def fit_bn(self, n_days):
        P = self.project
        self.records = simulate_records(n_days, P.horizon, P.fleet_size, P.parcels_per_day,
                                        self.city.n, seed=experiment_seed("bn-data"),
                                        cells=self.city.free_cells)
        self.bn = DelayBN().fit(self.records)
        self.bn.to_pgmpy()
        self.riskmap = RiskMap(self.bn, self.city.n, P.horizon, P.risk_lambda)
        return self.bn


def load_weights() -> Weights:
    if os.path.exists(TUNED_PATH):
        try:
            with open(TUNED_PATH, encoding="utf-8") as f:
                d = json.load(f)
            return Weights(**{k: v for k, v in d.get("weights", {}).items()
                              if k in Weights.__dataclass_fields__})
        except Exception:
            pass
    return Weights()


def save_weights(w: Weights, extra: dict | None = None):
    from config import stamp
    os.makedirs(PROJECT_RESULTS, exist_ok=True)
    with open(TUNED_PATH, "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp(), "weights": w.__dict__, **(extra or {})}, f, indent=2)
