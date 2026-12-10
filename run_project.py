"""Semester project pipeline - ONE command that reproduces every project result.

    python run_all.py                       # = python run_all.py --project = python run_project.py
    python run_all.py --quick               # fast pass for a live viva change (~5 min)
    python run_all.py --quick --fleet 3     # e.g. the instructor changes one parameter
    python run_all.py --quick --capacity 4 --lambda 1.0 --bays 1
    python run_all.py --quick --event 4:road_closure:1 --event 7:rush_parcel:5
    python run_all.py --rerun-llm           # query the local Ollama models again (Task 4)
    python run_all.py --skip 4              # skip a task (1..4)

Outputs (all stamped with the names and CMS IDs of the group): results_project/tables
(CSV / Markdown / LaTeX), results_project/figures (PNG / PDF), results_project/logs, and the
report in report_project/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
for _s in (sys.stdout, sys.stderr):        # Windows consoles / redirected logs use cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
warnings.filterwarnings("ignore", category=FutureWarning)


def main(argv=None):
    from config import MEMBERS, stamp
    from tower.pconfig import PROJECT_RESULTS, add_project_args, settings_from_args
    p = add_project_args(argparse.ArgumentParser(description=__doc__,
                                                 formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--quick", action="store_true", help="fewer games / days (viva mode)")
    p.add_argument("--rerun-llm", action="store_true", help="query the local LLM(s) again")
    p.add_argument("--skip", action="append", default=[], choices=list("1234"),
                   help="skip a task (repeatable)")
    p.add_argument("--no-report", action="store_true", help="do not rebuild the report")
    p.add_argument("--workers", type=int, help="parallel worker processes")
    args = p.parse_args(argv)
    settings = settings_from_args(args)

    t_start = time.perf_counter()
    print("=" * 100)
    print("CS-370 Semester Project - Smart City Delivery Control Tower")
    print(stamp())
    print("=" * 100)
    from tower.system import ControlTower
    tower = ControlTower(settings)
    P = tower.project
    info = {"stamp": stamp(), "members": MEMBERS, "quick": args.quick,
            "project": P.describe(), "oel_world": tower.city.world.describe(),
            "settings": json.loads(settings.to_json())}
    print(json.dumps(info["project"], indent=1, default=str))
    os.makedirs(PROJECT_RESULTS, exist_ok=True)
    with open(os.path.join(PROJECT_RESULTS, "settings_used.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=str)

    from experiments_project import t1_rival, t2_csp, t3_risk, t4_system
    timings = {}
    if "1" not in args.skip:
        t = time.perf_counter(); t1_rival.run(tower, quick=args.quick, workers=args.workers)
        timings["T1"] = time.perf_counter() - t
    if "2" not in args.skip:
        t = time.perf_counter(); t2_csp.run(tower, quick=args.quick)
        timings["T2"] = time.perf_counter() - t
    if "3" not in args.skip:
        t = time.perf_counter(); t3_risk.run(tower, quick=args.quick)
        timings["T3"] = time.perf_counter() - t
    if "4" not in args.skip:
        t = time.perf_counter()
        t4_system.run(tower, quick=args.quick, workers=args.workers, rerun_llm=args.rerun_llm)
        timings["T4"] = time.perf_counter() - t
    from experiments_project import figures
    figures.run(tower)
    if not args.no_report:
        try:
            from report_project import build_report
            build_report.build()
        except Exception as e:      # results are already saved; the report is a convenience
            print(f"[report] skipped: {e}")
    total = time.perf_counter() - t_start
    print("\n" + "=" * 100)
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()) + f", total={total:.1f}")
    print(f"Tables : {os.path.join(PROJECT_RESULTS, 'tables')}")
    print(f"Figures: {os.path.join(PROJECT_RESULTS, 'figures')}")
    print(stamp())
    print("=" * 100)


if __name__ == "__main__":
    main()
