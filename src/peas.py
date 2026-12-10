"""Part A - PEAS description and environment classification, generated from the instance
so that every number quoted matches the live world (and changes if a parameter changes)."""
from __future__ import annotations


def peas(world) -> list:
    w = world
    tc = ", ".join(f"{k} {v}" for k, v in w.terrain_cost.items())
    return [
        ("Performance",
         f"Deliver all {len(w.stops)} parcels; minimise total travel cost ({tc}; teleport "
         f"{w.tunnel_cost:g}); never be caught by the {w.adversary}; obey one-way streets; "
         f"respect van capacity {w.capacity}; few replans."),
        ("Environment",
         f"{w.n}x{w.n} grid city ({int(w.free.sum())} free cells, obstacle density "
         f"{w.inst['obstacle_density']}), depot {w.depot}, stops {w.stops}; "
         f"{len(w.tunnels)} teleport tunnel pairs, {int((w.oneway >= 0).sum())} one-way cells in "
         f"{len(w.oneway_segments)} street segments; a {w.adversary} rival (search depth "
         f"{w.rival_depth}); slip probability {w.slip}."),
        ("Actuators",
         "Move N/S/E/W (legal only along one-way arrows), TELEPORT at a tunnel mouth, WAIT; "
         "deliver parcel (automatic at a stop), reload (automatic at the depot)."),
        ("Sensors",
         "GPS cell, parcels on board / delivered, rival position, terrain + one-way map, tunnel "
         "map, odometer (cost so far), slip detector (actual vs intended cell)."),
    ]


def environment_classification(world) -> list:
    w = world
    return [
        ("Observable", "Fully",
         "The van sees the whole map, the one-way arrows, the tunnel pairs and the rival's cell "
         "(fog is not one of our twists)."),
        ("Deterministic", "Stochastic",
         f"Moves slip sideways with p = {w.slip}; the rival's moves are not known in advance. "
         "Teleports and one-way rules themselves are deterministic."),
        ("Episodic", "Sequential",
         "Every move changes position, load and the rival's distance; a wrong turn into a "
         "one-way street or a missed reload costs many future steps."),
        ("Static", "Dynamic",
         "The chaser moves every turn while the van deliberates; the world state changes "
         "independently of the van."),
        ("Discrete", "Discrete",
         f"Finite cells ({w.n}x{w.n}), finite actions (4 moves + teleport + wait), integer "
         f"loads 0..{w.capacity} and a 2^{len(w.stops)} delivered-mask."),
        ("Agents", "Multi-agent (competitive)",
         f"The {w.adversary} is an adversary with opposite goals -> zero-sum game in Part C."),
        ("Known", "Known",
         "Terrain costs, tunnel pairs and one-way rules are given by the instance; only slips "
         "and the rival's choices are uncertain."),
    ]


AGENT_TYPE = (
    "Utility-based (with a goal-based planner inside). A goal test alone ('all parcels "
    "delivered') cannot rank a cheap route against an expensive one, nor trade travel cost "
    "against the risk of capture; we need a utility: -cost for planning (A*) and the evaluation "
    "function E(s) for the game against the chaser.  A simple reflex agent fails because "
    "(1) the right action depends on history it does not keep (which parcels are delivered, "
    "current load) - the same cell needs different actions; (2) one-way streets create "
    "directed dead ends, so a 'move towards the nearest stop' rule loops forever; (3) tunnels "
    "make the best first move point AWAY from the goal; (4) the capacity twist requires a "
    "planned return to the depot; (5) after a slip it cannot reason about the new state.")
