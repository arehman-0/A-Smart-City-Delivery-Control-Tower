# A Smart-City Delivery Control Tower

**CS-370 Artificial Intelligence, Semester Project (Fall 2026)**
**Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)**

Our OEL delivery city becomes a small delivery company. One control tower competes with a rival,
schedules a fleet of vans, estimates the risk of delays, and answers requests in plain language.
The OEL route planner is the core of the system, and every new part calls it through two functions:
`plan(start, goals)` and `cost(a, b)`.

![Architecture](results_project/figures/P0_architecture.png)

| Task | Technique (all written from scratch) | Headline result |
|---|---|---|
| 1. Rival agent | Minimax and Alpha-Beta on a 7×7 game, with our move ordering and a 7-feature evaluation | Alpha-Beta searches **76% fewer nodes** at depth 4 (**92%** at depth 6), with identical decisions. Interceptions fall from **37% to 27%** |
| 2. Fleet scheduling | CSP with rules (a)–(f): backtracking with MRV, forward checking and LCV; min-conflicts | Solves the 107-parcel stress test in **~140 assignments**; plain backtracking gives up after 100,000. **Proves 2 stress variants unsatisfiable** |
| 3. Delivery risk | Bayesian network with tables counted from 3,000 simulated days; pgmpy exact inference; our rejection sampling | Shows **explaining away** (0.81 → 0.53). Sampling error **0.004** at 100k samples |
| 4. Control tower | Daily loop (CSP → routing → moves with slips and rivals → reschedule) and an LLM dispatcher with 4 validated tools | Scheduling raises on-time delivery from **16% to 79%** (disrupted days) and **99%** (normal days). The local `qwen3.5:9b` dispatcher gets **10/10** requests right |

## Live animation (this branch)

The `Project-Animation` branch adds a **live, game-like pygame window** that runs the real
control-tower code and animates every task.

```powershell
pip install -r requirements.txt          # includes pygame-ce
python animate.py                        # open the animation window
python animate.py --scene schedule       # start on one scene: day | chase | schedule | risk
python animate.py --gif                  # re-render the GIFs below (headless)
```

| Scene | What you see |
|---|---|
| **1 Fleet day (Task 4)** | A whole simulated day. Four vans drive their CSP trips with risk-aware routes. Parcels turn green (on time) or orange (late). Chasers hunt the vans, and the three disruptions hit live: a **swarm of 4 chasers**, a **depot outage** and a **van breakdown**, each followed by a reschedule. Also shows each van's status, battery, the timeline of its day and the control-tower log. `C` switches C2/C1/C0, `D` turns the disruptions on or off, `N` moves to the next day, `V` shows the delay map |
| **2 Rival chase (Task 1)** | One trip against the chaser. The 7×7 game board is shown enlarged, with our **7 evaluation features × weights** as live bars, plus slips and replans |
| **3 CSP schedule (Task 2)** | Backtracking builds the 107-parcel schedule live: each MRV pick, assignment, forward-checking prune and backtrack, on a vans × slots grid. `M` changes the solver and `I` the instance |
| **4 Risk map (Task 3)** | P(delay) from the Bayesian network over a whole day in each weather, with the plain and risk-aware routes redrawing as the risk changes, and explaining away |

<p float="left">
  <img src="results_project/animations/project_day.gif" width="49%" />
  <img src="results_project/animations/project_chase.gif" width="49%" />
</p>
<p float="left">
  <img src="results_project/animations/project_schedule.gif" width="49%" />
  <img src="results_project/animations/project_risk.gif" width="49%" />
</p>

**Controls:** `SPACE` play/pause · `←/→` step · `↑/↓` speed · `R` new episode · `1-4` switch scene ·
`G` record a GIF · `P` screenshot · `H` help (scene-specific keys are listed there) · `ESC` quit.

## Branches

| Branch | Contents |
|---|---|
| `main` | The OEL (Autonomous Delivery Agent) as submitted |
| `Project` | The semester project **plus** the OEL. Both run from here |
| `OEL-Animation` | `main` + a live pygame animation of the OEL |
| `Project-Animation` | `Project` + a live pygame animation of the project (this branch) |

On `Project`, nothing needs switching: `python run_all.py` runs the project and `python run_all.py --oel`
runs the OEL.

## Quick start

```powershell
pip install -r requirements.txt
ollama pull qwen3.5:9b ; ollama pull qwen3.5:4b     # local LLM, no API key needed
python run_all.py                                    # all tables and figures (~30 min)
python -m streamlit run dashboard.py                 # the control-tower dashboard
```

| | Semester project | OEL |
|---|---|---|
| reproduce everything | `python run_all.py` | `python run_all.py --oel` |
| user interface | `python -m streamlit run dashboard.py` | `python -m streamlit run app.py` |
| code | `tower/`, `experiments_project/` | `src/`, `experiments/` |
| results | `results_project/` | `results/` |

The LLM runs are cached in `results_project/llm_cache.json`, so the results can be reproduced without
a GPU.

## Our instance

```powershell
python new_instance.py --project 00000458128 00000457172 00000462562
```

| Item | Value |
|---|---|
| City (from the OEL) | `d30f67fa`: 38×38 grid, depot (25,0), 6 stops, teleport tunnels and one-way streets |
| Rival | chaser, search depth 3; slip probability 0.16 |
| Fleet | 4 vans, capacity 5. Capabilities: V0 hazmat, V1 standard only, V2 hazmat, V3 fragile |
| Parcels | 35 per day; the stress test has 107 |
| Time | 10 slots per day; each time window is 2 slots |
| Charging bays | 2 |
| Extra risk causes | sensor outage, driver fatigue |
| Risk factor λ | 1.99 |
| Disruptions | slot 2 rival swarm (4 chasers) · slot 6 depot outage (2 slots) · slot 8 breakdown of V1 |

The CMS IDs must be given on the command line. Without them the script hashes an empty string and
returns the wrong instance, `e3b0c442`.

![City map](results_project/figures/P0_city_map.png)

---

## Results

Every table and figure is produced by `python run_all.py` and carries the three names and CMS IDs.
The tables are in `results_project/tables/` as CSV, Markdown and LaTeX, and the figures are in
`results_project/figures/` as PNG and PDF.

### Task 1: Rival agent (adversarial search)

The van (MAX) and the chaser (MIN, depth 3) play on a 7×7 board centred between them. Our
evaluation function has seven features: progress to the next stop, distance to the chaser, battery
margin, parcels delivered, mobility, tunnel escape, and **slip danger** (the chaser is one slip away).
After every slip the van replans with the OEL planner.

| Depth | Minimax nodes | Alpha-Beta + our ordering | Saved |
|---:|---:|---:|---:|
| 2 | 20.6 | 13.0 | 37% |
| 3 | 88.2 | 38.5 | 56% |
| 4 | 368.6 | 90.2 | 76% |
| 5 | 1,547.4 | 234.9 | 85% |
| 6 | 6,443.7 | 517.7 | 92% |

| Agent (100 games, Wilson 95% CI) | Win | Draw | Loss |
|---|---|---|---|
| Planner only (ignores the rival) | 63.0% [53.2, 71.8] | 0.0% | 37.0% [28.2, 46.8] |
| Alpha-Beta, tuned weights | 63.0% [53.2, 71.8] | 10.0% | **27.0% [19.3, 36.4]** |

<p float="left">
  <img src="results_project/figures/T1a_nodes_by_depth.png" width="49%" />
  <img src="results_project/figures/T1c_win_draw_loss.png" width="49%" />
</p>

### Task 2: Fleet scheduling (CSP)

Each parcel's variable is X_p = (vehicle, slot). The rules are:

* (a) the delivery is inside the parcel's time window;
* (b) special parcels go only on capable vans;
* (c) a van carries at most its capacity;
* (d) travel times, checked with `cost()`: pairs of parcels plus an exact tour of each trip;
* (e) charging bays;
* (f) **tunnel exclusivity**, from our twist: one van per tunnel per slot.

| Stress test (107 parcels, 10 seeds) | Solved | Assignments tried | Time (s) |
|---|---|---|---|
| Backtracking (chronological) | 0% | 100,000 (limit) | 1.6 |
| Backtracking + MRV | 10% | 73,823 | 1.6 |
| Backtracking + MRV + FC | 70% | 10,091 | 4.2 |
| **Backtracking + MRV + FC + LCV** | **80%** | **140** | **0.19** |
| Min-conflicts | 80% | 55,468 | 10.2 |

The other 20% are **unsatisfiable**: fragile parcels can only travel on V3. Backtracking proves this;
min-conflicts cannot.

<p float="left">
  <img src="results_project/figures/T2d_schedule_gantt.png" width="49%" />
  <img src="results_project/figures/T2c_minconflicts_convergence.png" width="49%" />
</p>

### Task 3: Delivery risk (Bayesian network)

The network has 7 nodes: Weather, RushHour and Corridor point to Congestion; Weather points to
SensorOutage; RushHour points to DriverFatigue; and Congestion, SensorOutage and DriverFatigue point to
Delay. Every table is counted from 3,000 simulated days (105,000 delivery legs).

| Question (exact inference with pgmpy) | Answer |
|---|---|
| P(delay \| rainy rush hour) | 0.739 |
| P(delay \| east corridor, rush hour) | 0.823. Yes, the east corridor is risky |
| P(congestion \| delay) | 0.809 |
| P(congestion \| delay, sensor outage) | **0.530** (explaining away) |

Our rejection sampling matches exact inference within 0.004 at 100k samples. Risk-aware costs
c·(1 + λ·P(delay)) make the planner route around congested corridors:

<p float="left">
  <img src="results_project/figures/T3a_bn_graph.png" width="49%" />
  <img src="results_project/figures/T3f_risk_route.png" width="49%" />
</p>

### Task 4: Integrated control tower and LLM dispatcher

* **C0**: the OEL planner only. Cost-optimal tours that ignore time windows.
* **C1**: C0 plus CSP scheduling and rescheduling at disruptions.
* **C2**: C1 plus risk-aware costs.

| 30 days with disruptions | On-time % | Route cost | Interceptions |
|---|---|---|---|
| C0 | 16.0 ± 2.1 | 5,906 ± 336 | 4.70 ± 0.78 |
| C1 | 79.4 ± 3.2 | 7,213 ± 444 | 4.00 ± 0.91 |
| C2 | 79.7 ± 2.5 | 7,262 ± 505 | 4.07 ± 0.85 |

On normal days C1 and C2 reach **98.6%** on time. C2 changes individual routes but does not differ
significantly from C1 at fleet level; the report discusses why.

| LLM dispatcher (10 plain-language requests) | Success | Wrong tool |
|---|---|---|
| `qwen3.5:9b` | 10/10 | 0 |
| `qwen3.5:4b` | 9/10 | 1 |

The dispatcher has four tools: `plan_route`, `simulate`, `reschedule` and `query_risk`. Every argument
is validated before a tool runs. Without validation, 5 of 9 injected faults give **silently wrong
answers**; with it, all 9 are rejected with a reason.

<p float="left">
  <img src="results_project/figures/T4a_configs.png" width="49%" />
  <img src="results_project/figures/T4d_demo_timeline.png" width="49%" />
</p>

---

## Live parameter changes (viva)

```powershell
python run_all.py --quick --fleet 3
python run_all.py --quick --capacity 4 --bays 1
python run_all.py --quick --lambda 1.0 --parcels 45
python run_all.py --quick --slip 0.3 --depth 4
python run_all.py --quick --event 4:road_closure:1 --event 7:rush_parcel:5
python run_all.py --quick --event none      # a day without disruptions
python run_all.py --rerun-llm               # query the local models again
```

The same parameters are controls in the dashboard sidebar.

## Repository layout

| Path | What |
|---|---|
| `new_instance.py` | the instructor's instance generator, with `--project` |
| `tower/core.py` | **core API**: `plan(start, goals)` and `cost(a, b)`, built on the OEL world, A* and h_TDM |
| `tower/rival.py` | Task 1: game, Minimax, Alpha-Beta, evaluation function, games with slips and replanning |
| `tower/csp.py` | Task 2: CSP model, backtracking (MRV, FC, LCV), min-conflicts, verifier |
| `tower/risk.py` | Task 3: traffic simulator, Bayesian network, exact inference, rejection sampling, risk map |
| `tower/daysim.py` | Task 4: daily simulation loop, disruptions, configurations C0/C1/C2 |
| `tower/dispatcher.py`, `tower/llm.py` | Task 4: tools, validation layer, ReAct loop on Ollama |
| `tower/pconfig.py`, `tower/parcels.py`, `tower/system.py` | parameters and CLI flags, parcels, the `ControlTower` |
| `experiments_project/` | one experiment module per task |
| `animate.py`, `animation/` | live pygame animation: engine and the four scenes |
| `dashboard.py` | Streamlit dashboard: map, routes, schedule, risk, rival, daily simulation, dispatcher |
| `run_all.py`, `run_project.py`, `run_oel.py` | entry points |
| `src/`, `experiments/`, `app.py`, `oel_instance.py`, `config.py` | the OEL (reused as the core) |
| `PROJECT_PLAN.md`, `PLAN.md` | plans for the project and the OEL |

## Academic integrity

Every search algorithm, Minimax, Alpha-Beta, backtracking, forward checking, min-conflicts and
rejection sampling is our own code. pgmpy is used only to hold the Bayesian network and for exact
inference. We use no networkx path functions, simpleai, AIMA code, python-constraint or OR-Tools.

## License

[MIT](LICENSE)
