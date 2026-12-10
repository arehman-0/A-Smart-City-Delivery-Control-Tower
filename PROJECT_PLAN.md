# CS-370 Semester Project — Smart City Delivery Control Tower (plan)

**Team:** Abdul Rehman (00000458128) · Mushaf Ali Measum (00000457172) · Sibas Ayyub Khan (00000462562)

## 0. Instance

`python new_instance.py --project 00000458128 00000457172 00000462562` gives the same OEL city
`d30f67fa` (38×38, chaser at depth 3, slip 0.16, teleport tunnels + one-way streets) plus:

| Field | Value |
|---|---|
| Fleet | 4 vans, capacity 5 parcels |
| Capabilities | V0 {standard, hazmat} · V1 {standard} · V2 {standard, hazmat} · V3 {standard, fragile} |
| Special classes | hazmat, fragile |
| Parcels | 35 / day; stress test 107 |
| Time | 10 slots / day, time window width 2 slots |
| Charging bays | 2 (= depot limit, rule e) |
| BN extra causes | sensor_outage, driver_fatigue |
| Risk λ | 1.99 |
| Disruptions | slot 2 `rival_swarm` (4 chasers for the slot) · slot 6 `depot_outage` (2 slots) · slot 8 `vehicle_breakdown` (V1) |

> Running the script **without** the IDs gives `e3b0c442` (the hash of an empty string): that is not our instance.

## 1. Decisions

* The project lives in the same folder as the OEL. The OEL code (`src/`, `experiments/`, `app.py`) is left
  unchanged and is reused as the core. Separate commands run each part:
  * `python run_all.py --project` (the default) reproduces every project result. `python run_all.py --oel` runs the OEL.
  * `python -m streamlit run dashboard.py` opens the project dashboard. `python -m streamlit run app.py` opens the OEL UI.
* CSP rule (f), from the teleport-tunnel twist: **tunnel exclusivity**. A tunnel carries at most one van per slot.
* `rival_swarm` with target 4 means **4 chasers are active during slot 2**.
* The stack is the same as the OEL: IEEEtran LaTeX (Overleaf), a Word copy and a PDF, local Ollama `qwen3.5:9b` (with `4b` as a comparison), Streamlit, and pgmpy.

## 2. Code layout (new)

```
tower/                 control-tower package (project code)
  pconfig.py           project instance, ProjectSettings, CLI flags for live viva changes
  core.py              plan(start, goals[, risk]) and cost(a, b), wrapping the OEL World + A*/h_TDM
  parcels.py           seeded daily parcels (destination, class, time window) + stress instance
  rival.py             Task 1: 7x7 game, Minimax, Alpha-Beta, 6-feature evaluation, episode sim
  csp.py               Task 2: model, constraint table, backtracking (MRV+FC+LCV), min-conflicts
  risk_sim.py          Task 3: ground-truth delay simulator (mechanistic, not tables)
  bayes.py             Task 3: CPTs by counting, pgmpy exact inference, our rejection sampling
  riskmap.py           Task 3: P(delay) per cell/slot -> risk-aware costs c*(1 + λ P)
  daysim.py            Task 4: daily loop (CSP -> routes -> moves with slips/rivals -> reschedule)
  dispatcher.py        Task 4: plan_route / simulate / reschedule / query_risk + validation
  llm.py               Task 4: Ollama tool-calling loop (reuses src/llm_agent.py)
  outputs.py           stamped tables/figures into results_project/
experiments_project/   t1_rival.py, t2_csp.py, t3_risk.py, t4_system.py, figures.py
report_project/        content.py, build_report.py -> main.tex (IEEE), Project_Report.docx/.pdf
dashboard.py           Streamlit control tower (map, routes, schedule, risk, rival, dispatcher)
run_project.py         project pipeline (also called by run_all.py --project)
```

## 3. Tasks

**Core.** `cost(a, b)` is the exact shortest-path cost on the directed, tunnel-aware graph. It uses a cached
reverse Dijkstra from the OEL. `plan(start, goals)` is OEL A* with h_TDM over any set of goal cells and can
optionally take a risk-scaled cost layer.

**Task 1: rival.**
* Use a 7×7 window. The van is MAX, the chaser is MIN at depth 3.
* Write Minimax and Alpha-Beta from scratch. Alpha-Beta uses our move ordering.
* The evaluation function has 6 features: progress to the next stop, distance to the rival, battery margin
  (remaining charge minus the cost back to the depot), parcels delivered, mobility, and tunnel escape.
* Tune the weights by grid search over games.
* Slips happen with p = 0.16 and trigger a replan.
* Report:
  * nodes searched per depth (1–6) for Minimax and Alpha-Beta, with and without ordering;
  * W/D/L over 100 games with Wilson 95% CIs;
  * the replan rate.

**Task 2: fleet CSP.**
* Variable: X_p = (vehicle, slot) for each parcel p.
* Constraints:
  * (a) the slot is inside p's time window;
  * (b) the parcel's class is supported by the vehicle;
  * (c) at most 5 parcels per (vehicle, slot);
  * (d) the depot→parcels→depot trip fits in one slot, checked with `cost()`: a pairwise table plus an n-ary tour check;
  * (e) at most 2 vans use the depot per slot;
  * (f) tunnel exclusivity.
* Disruptions shrink the domains.
* Solvers:
  * backtracking with MRV, forward checking and LCV for the daily 35 parcels;
  * min-conflicts for the 107-parcel stress test, also run on the daily instance for the table.
* Report assignments tried, run time and CIs over seeds.

**Task 3: risk.**
* A ground-truth simulator generates the data. Weather, rush hour, corridor, congestion, sensor outage,
  driver fatigue and delay come from a mechanistic process.
* Bayesian network:
  * 7 nodes (Weather, RushHour, Corridor → Congestion; Weather → SensorOutage; RushHour → DriverFatigue;
    Congestion + SensorOutage + DriverFatigue → Delay);
  * CPTs counted from ≥ 2,000 simulated days with Laplace smoothing;
  * exact inference with pgmpy, answering ≥ 3 queries including explaining away;
  * our own rejection sampling at 1k and 100k samples.
* Risk-aware costs are c·(1 + 1.99·P(delay)), with one example of a route that changes.

**Task 4: integration.**
* Daily loop: CSP, then risk-aware routes per van, then step-by-step moves with slips, the chaser (4 chasers in slot 2) and Alpha-Beta evasion, then a CSP reschedule at each disruption.
* An LLM dispatcher gets 4 validated tools. Test it with 10 plain-language requests and log every wrong tool or invented value, on 9b and 4b.
* Run C0 (OEL planner with greedy dispatch), C1 (+ CSP) and C2 (+ risk-aware costs) over 30 days.
  Report on-time rate, route cost and interceptions as mean ± 95% CI.

## 4. Deliverables

* `run_all.py` with one command and `--quick` for the viva.
* `dashboard.py`.
* An 8–10 page IEEE report with formal models (PEAS, CSP, network), results, limitations and half a page on ethics.
* Every output is stamped with all three names and CMS IDs.
