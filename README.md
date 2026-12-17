# CS-370 OEL — Autonomous Delivery Agent under Uncertainty and Competition

**CS-370 Artificial Intelligence, Open Ended Lab (Fall 2026)**
**Abdul Rehman (00000458128) | Mushaf Ali Measum (00000457172) | Sibas Ayyub Khan (00000462562)**

A delivery van plans its tour through a grid city with search, dodges a rival with adversarial
search, and takes orders from a local LLM dispatcher.

> Branches: `main` = the OEL, `OEL-Animation` = the OEL + a live animation (this branch),
> `Project` = the semester project (it reuses this OEL code as its core), `Project-Animation` = the
> project + its live animation.

Instance `d30f67fa`: 38×38 grid · 6 stops · **chaser** rival (depth 3) · slip 0.16 · assigned twists
**teleport tunnels** and **one-way streets** · our third twist: **van capacity (C = 3)**.

![Instance map](results/figures/A_instance_map.png)

## Live animation (this branch)

The `OEL-Animation` branch adds a **live, game-like pygame window** that runs the real OEL code and
animates it.

```powershell
pip install -r requirements.txt          # includes pygame-ce
python animate.py                        # open the animation window
python animate.py --scene search         # start on one scene: tour | search | tree
python animate.py --gif                  # re-render the GIFs below (headless)
```

| Scene | What you see |
|---|---|
| **1 Delivery tour vs chaser** | The van does its full 6-stop tour (reloads at the depot, C = 3) through tunnels and one-way streets. It follows its A* route, slips and replans, and switches to Alpha-Beta inside a 9×9 window when the chaser comes close |
| **2 Search algorithms exploring** | BFS, UCS and A* (h_TDM) expand nodes side by side **at the same speed**. A* finishes long before the others. `F` switches to the full 6-stop tour |
| **3 Minimax vs Alpha-Beta tree** | The same position is searched twice. Minimax visits every node; Alpha-Beta crosses out the pruned branches and reaches the same root value |

<p float="left">
  <img src="results/animations/oel_tour.gif" width="49%" />
  <img src="results/animations/oel_search.gif" width="49%" />
</p>
<img src="results/animations/oel_tree.gif" width="70%" />

**Controls:** `SPACE` play/pause · `←/→` step · `↑/↓` speed · `R` new episode · `1-3` switch scene ·
`G` record a GIF · `P` screenshot · `H` help (scene-specific keys are listed there) · `ESC` quit.

## Quick start

```powershell
pip install -r requirements.txt
ollama pull qwen3.5:9b ; ollama pull qwen3.5:4b      # local LLM for Part D (no API key)
python run_all.py                                     # every table and figure (~15 min)
python -m streamlit run app.py                        # the UI (http://localhost:8501)
```

The instance is regenerated from the CMS IDs on every run:
`python oel_instance.py 00000458128 00000457172 00000462562`.

## Results

Every table and figure is produced by `python run_all.py` and carries the three names and CMS IDs.
The tables are in `results/tables/` as CSV, Markdown and LaTeX, and the figures are in
`results/figures/`.

### Part A: World model

The cost map and the legal-move masks are built with NumPy array operations. On the 38×38 grid this is
**10.7×** faster than a Python loop for the cost map and **19.8×** for the move masks; on a 608×608
grid the move masks are **373×** faster.

### Part B: Route planning with our heuristic h_TDM

h_TDM = the exact (reverse-UCS) distance to the nearest required node + a minimum spanning tree over
the remaining stops, plus a depot term for reloading. It is proven admissible and was checked on all
**223,992 reachable states**.

| Full tour (6 stops, C = 3) | Cost | Nodes expanded | Time (ms) |
|---|---:|---:|---:|
| BFS | 497 | 124,498 | 1,442 |
| UCS (optimal) | 473 | 138,766 | 3,845 |
| Greedy (h_TDM) | 549 | 158 | 7 |
| **A\* (h_TDM)** | **473** | **557** | **28** |

| Heuristic | Overestimates (of 223,992 states) | Mean h/h* |
|---|---:|---:|
| Manhattan × c_min (textbook baseline) | 461 (**not admissible**: tunnels break it) | 0.163 |
| Farthest stop (baseline 2) | 0 | 0.291 |
| **h_TDM (ours)** | **0** | **0.932** |

<p float="left">
  <img src="results/figures/B_optimal_route.png" width="49%" />
  <img src="results/figures/B_heuristic_nodes.png" width="49%" />
</p>

### Part C: The rival (Minimax and Alpha-Beta)

| Depth | Minimax nodes | Alpha-Beta + our ordering | Saved |
|---:|---:|---:|---:|
| 3 (rival depth) | 80.2 | 35.3 | 56% |
| 4 | 323.6 | 81.5 | 75% |
| 6 | 5,635.4 | 396.4 | 93% |

| Agent (100 games, Wilson 95% CI) | Win | Loss |
|---|---|---|
| Planner only (ignores the rival) | 45.0% [35.6, 54.8] | 55.0% |
| Alpha-Beta, tuned weights (ours) | **64.0% [54.2, 72.7]** | **35.0%** |

<p float="left">
  <img src="results/figures/C_nodes_by_depth.png" width="49%" />
  <img src="results/figures/C_win_draw_loss.png" width="49%" />
</p>

### Part D: LLM dispatcher (local Ollama model)

| Agent (24 requests) | Success |
|---|---|
| `qwen3.5:9b` | 23/24 (95.8%) |
| `qwen3.5:4b` | 22/24 (91.7%) |
| Direct planner (ground truth) | 24/24 |

Every argument the model produces is validated before a tool runs. In a fault-injection test, **37 of
236** argument sets became silently wrong plans without validation; with validation, none did.

![Fault injection](results/figures/D_fault_injection.png)

### Part E: User interface

![UI](results/figures/E_ui_screenshot.png)

## Live change in the viva (rerun in under 5 min)

```powershell
python run_all.py --quick --slip 0.5
python run_all.py --quick --stop 3=10,12          # move stop 3
python run_all.py --quick --start 20,1            # move the depot
python run_all.py --quick --no-twist one_way_streets
python run_all.py --quick --depth 5 --capacity 2 --tunnel-cost 8
python run_all.py --rerun-llm                     # query the local model again (Part D)
```

The same parameters are sliders in the UI sidebar.

## Layout

| Path | What |
|---|---|
| `oel_instance.py` | the instructor's instance generator |
| `config.py` | members, `stamp()`, all parameters, CLI overrides |
| `src/world.py`, `src/peas.py` | **Part A**: NumPy grid, cost map, twists, slip simulator, PEAS |
| `src/problem.py`, `src/search.py`, `src/heuristics.py` | **Part B**: search problem, BFS/UCS/DLS/IDS/Greedy/A* from scratch, h_TDM |
| `src/game.py`, `src/simulate.py` | **Part C**: Minimax, Alpha-Beta, evaluation function, simulation against the chaser |
| `src/dispatcher.py`, `src/llm_agent.py` | **Part D**: tools, validation layer, ReAct loop on Ollama |
| `app.py` | **Part E**: Streamlit UI |
| `animate.py`, `animation/` | live pygame animation: engine and the three scenes |
| `experiments/` | one experiment module per part |
| `results/` | tables, figures, cached LLM runs |
| `PLAN.md`, `THIRD_TWIST_PROPOSAL.md` | the plan and the third-twist proposal |

## License

[MIT](LICENSE)
