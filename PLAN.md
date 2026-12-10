# CS-370 OEL — Project Plan (Autonomous Delivery Agent)

**Team:** Abdul Rehman (00000458128) · Mushaf Ali Measum (00000457172) · Sibas Ayyub Khan (00000462562)

## 0. Our instance (`python oel_instance.py 00000458128 00000457172 00000462562`)

| Field | Value |
|---|---|
| instance_id | `d30f67fa` (grid saved as `grid_d30f67fa.npy`) |
| Grid | 38 × 38, obstacle density 0.198 |
| Terrain cost | road 3 · grass 5 · mud 7 · ford 9 |
| Start (depot) | (25, 0) |
| Stops (6) | (22,13) (20,29) (10,6) (12,33) (28,6) (28,12) |
| Rival | **chaser**, search depth **3** |
| Slip probability | **0.16** |
| Assigned twists | **teleport_tunnels**, **one_way_streets** |

> Note: `grid_e3b0c442.npy` came from running the script with **no** CMS IDs (`e3b0c442` is the SHA-256 of an empty string). It is the wrong instance and will be moved to `_archive/`.

The instance doesn't say *where* the tunnels and one-way streets are, so we generate them deterministically from the instance hash. The instructor can regenerate them from the CMS IDs alone.

## 1. Repository layout

```
oel/
├── oel_instance.py          # instructor script (unchanged)
├── config.py                # MEMBERS, instance loading, every tunable parameter, CLI overrides
├── run_all.py               # ONE command → every table + figure in the report
├── app.py                   # Streamlit UI
├── requirements.txt, README.md
├── src/
│   ├── world.py             # Part A: NumPy grid, vectorised cost map, twist generation, simulator (slip)
│   ├── peas.py              # Part A: PEAS + environment classification (also printed/exported)
│   ├── problem.py           # Part B: DeliveryProblem state = (pos, delivered_mask, +twist state)
│   ├── search.py            # Part B: BFS, UCS, DLS, IDS, Greedy, A* (from scratch, instrumented)
│   ├── heuristics.py        # Part B: our heuristic + baselines + inadmissible variant
│   ├── game.py              # Part C: reduced game, Minimax, Alpha-Beta + move ordering, eval fn
│   ├── rival.py             # Part C: chaser rival policy
│   ├── llm_agent.py         # Part D: Ollama tool-calling ReAct agent + validation layer
│   ├── stats.py             # mean ± 95% CI (t-dist), Wilson CI for win/draw/loss rates
│   └── stamp_utils.py       # stamps names+CMS IDs on every plot/table/log
├── experiments/             # partA_bench.py, partB_*.py, partC_*.py, partD_*.py, partE_*.py
├── results/                 # CSV tables + PNG figures (all stamped) + LLM run cache (JSON)
└── report/                  # IEEE report source + figures
```

## 2. Part A — World model and formalisation
- Load the grid into NumPy and build the cost map with vectorised operations: `cost_lut[grid]` with `-1 → inf`, plus tunnel and one-way masks. Benchmark it against a pure-Python double loop (`timeit`, repeated runs) and report the speed-up.
- **Twist 1, teleport tunnels:** K tunnel pairs on free cells, chosen from the instance seed. Entering a mouth allows a `TELEPORT` action to the paired mouth at a fixed cost. This adds non-local edges to the transition model, so **plain Manhattan distance is no longer admissible**, which is a key point for the report and viva.
- **Twist 2, one-way streets:** a seeded set of street segments that only allow travel in one direction. The graph becomes directed, so distances are asymmetric. Solvability is re-checked with *directed* reachability: depot → every stop → every stop.
- PEAS and environment classification, each justified by the twists. For example, slip makes the environment stochastic, the chaser makes it multi-agent and dynamic, tunnels and one-way streets affect the transition model, and the world is fully observable. We also explain why a goal-based or utility-based agent fits and why a simple reflex agent fails (it loops at one-way dead ends, can't plan tunnel shortcuts, and has no memory of which parcels are delivered).

## 3. Part B — Route planning
- Write BFS, UCS, DLS, IDS, Greedy and A* from scratch. Each one is instrumented to record nodes expanded, runtime, peak frontier+explored memory (`tracemalloc` and node counts) and solution cost.
- **State:** `(row, col, delivered_bitmask[, third-twist state])`. Teleport and one-way rules live in `successors()`.
- **Our heuristic, "Tunnel-aware Directed MST" (h_TDM):**
  1. Precompute exact one-way- and tunnel-aware shortest distances *into* each stop with a reverse UCS that we write ourselves: `D[stop][cell]`.
  2. h(s) = min over undelivered stops u of D[u][pos] + MST(undelivered), with edge weights min(D[a][b], D[b][a]).
  - Admissibility proof: any completion must first reach some undelivered stop (cost ≥ the min term), then visit the rest. A Hamiltonian path over them costs at least their MST, and the symmetric-min edge weights only lower the bound.
  - Consistency is checked empirically on every edge the search generates, and violations are counted.
- **Baselines:** (a) Manhattan to the nearest stop × c_min, shown to be inadmissible because of tunnels (we count violations); (b) a tunnel-corrected Manhattan; (c) the distance to the farthest undelivered stop.
- **Inadmissible variant:** weighted A* (w = 1.5, 2, 3) and h_TDM plus a "sum of distances" term. We report how many nodes each saves and the gap to the optimal cost.
- **IDS vs A* under a memory limit:** capped node budgets. IDS keeps an on-path cycle check (a set of states on the current path, so its memory is O(depth)). A* fails when its frontier exceeds the cap. IDS runs on reduced sub-problems, because the full tour depth (~150 moves) is beyond reach, and we discuss that honestly.

## 4. Part C — The rival (chaser, depth 3)
- **Reduced game:** a local window (for example 9×9) around our agent, plus the next-stop target projected onto the window border. Turn-based, MAX = our agent, MIN = chaser.
- Minimax, then Alpha-Beta with **our own move ordering**: moves sorted by exact oracle distance to the next stop, then by rival distance, with a killer-move table. We report node counts for depths 2…3 (the rival's limit) and extend to 6, with the percentage saved by pruning.
- **Our evaluation function** (≥ 4 weighted features): progress to the next stop (oracle distance), distance to the chaser, escape mobility (legal moves after one-way rules), tunnel escape proximity, terrain cost under the agent, and parcels delivered. Weights are tuned by a grid search over game outcomes.
- **Slip in the simulator:** with p = 0.16 the agent's move goes sideways, but Minimax and Alpha-Beta assume deterministic moves. We replan after every slip and report the replan rate, the extra cost, and what the deterministic assumption gets wrong, plus a sweep up to p = 0.5.
- **≥ 30 games (we'll run 100):** win = all parcels delivered, loss = caught, draw = step limit reached. We report rates with Wilson 95% CIs.

## 5. Part D — LLM dispatcher (local Ollama model)
- Native Ollama tool calling with our own ReAct loop, so every step is visible for the viva. LangChain is an optional add-on.
- **Tools:** `plan_route(algorithm, order, avoid_terrain, max_cost, ...)`, `simulate(steps)`, `get_instance_info()`, and twist tools `query_tunnels()` and `check_one_way(cell, direction)`.
- **20 dispatcher requests of increasing difficulty**, each with a hand-coded ground-truth constraint spec so results can be scored automatically.
- We compare LLM vs direct planner on success rate, cost and number of tool calls, and log every wrong tool, invented argument or ignored constraint.
- **Validation layer:** checks coordinates are in bounds and not obstacles, stop IDs and algorithm names are valid, and constraints are satisfiable. We run with and without it and report the improvement.
- Thought/Action/Observation traces of at least 2 runs, mapped to Sense–Reason–Act.
- LLM outputs are cached to JSON (temperature 0, fixed seed), so `run_all.py` reproduces the tables offline. `--rerun-llm` re-queries the model.

## 6. Part E — Integration, UI, evaluation
- **UI** shows the grid, tunnels, one-way arrows, the route, and the rival animation. It has an algorithm picker, sliders for slip, depth, window and heuristic, a stop editor and twist toggles, and a stamp on screen at all times.
- **`python run_all.py`** regenerates the instance and produces every CSV and PNG with stamps. `--quick` does a fast pass, and `--slip 0.5 --stop 3=10,12 --no-twist one_way` covers the **live viva change** (under 5 min).
- **Experiments:** ≥ 30 seeded scenarios per configuration (seeded from the CMS IDs), mean ± 95% CI, an ablation (h_TDM without the MST term, without tunnel awareness, without one-way awareness), and a failure analysis.
- Ethics and reflection section (half a page).

## 7. Report
An IEEE-format report of 8–10 pages, with every number pulled from `results/` and every figure stamped.

## 8. Execution order
A → B → C → D → E/UI → run_all → report → final verification run (fresh `python run_all.py`, UI smoke test).
