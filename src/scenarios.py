"""Seeded scenario generator for the experiments (>= 30 scenarios per configuration).

Same city, same twists; the depot and 4-6 stops are re-drawn with a seed derived from the
CMS IDs, and every scenario is checked for directed solvability."""
from __future__ import annotations

import copy

import numpy as np

from config import experiment_seed
from src.world import World


def world_with(world: World, start=None, stops=None) -> World:
    w = copy.copy(world)
    if start is not None:
        w.start = w.depot = tuple(start)
    if stops is not None:
        w.stops = [tuple(s) for s in stops]
    if not w.solvable():
        raise ValueError("unsolvable scenario")
    return w


def generate_scenarios(world: World, k: int = 30, tag: str = "scenarios", min_stops=4, max_stops=6):
    rng = np.random.default_rng(experiment_seed(tag))
    free = [tuple(map(int, x)) for x in np.argwhere(world.free)]
    out = []
    while len(out) < k:
        m = int(rng.integers(min_stops, max_stops + 1))
        pick = rng.choice(len(free), 1 + m, replace=False)
        cells = [free[i] for i in pick]
        try:
            out.append(world_with(world, cells[0], cells[1:]))
        except ValueError:
            continue
    return out
