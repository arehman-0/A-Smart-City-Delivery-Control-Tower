"""OEL pipeline: ONE command that reproduces every table and figure of the OEL report.

    python run_all.py --oel                 # = python run_oel.py   (~10-15 min)
    python run_all.py --oel --quick         # fast pass (~3-4 min) for a live viva change
    python run_all.py --oel --quick --slip 0.5 --stop 3=10,12 --no-twist one_way_streets
    python run_all.py --oel --rerun-llm     # re-query the local Ollama model(s) for Part D

All outputs go to results/ (tables as CSV/Markdown/LaTeX, figures as PNG/PDF), every one
stamped with the full names and CMS IDs of the group.  Afterwards the report is rebuilt
(report/main.tex tables + report/OEL_Report.docx).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import MEMBERS, RESULTS_DIR, add_cli_args, settings_from_args, stamp


def main():
    p = add_cli_args(argparse.ArgumentParser(description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--quick", action="store_true", help="fewer scenarios / games (viva mode)")
    p.add_argument("--rerun-llm", action="store_true", help="query the local LLM again for Part D")
    p.add_argument("--skip", action="append", default=[], choices=list("ABCDE"),
                   help="skip a part (repeatable)")
    p.add_argument("--no-report", action="store_true", help="do not rebuild the report files")
    args = p.parse_args()
    settings = settings_from_args(args)

    t_start = time.perf_counter()
    print("=" * 100)
    print("CS-370 OEL - Autonomous Delivery Agent under Uncertainty and Competition")
    print(stamp())
    print("=" * 100)

    from src.world import build_world
    world = build_world(settings)
    print(json.dumps(world.describe(), default=str, indent=1))
    with open(os.path.join(RESULTS_DIR, "settings_used.json"), "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp(), "members": MEMBERS, "settings": json.loads(settings.to_json()),
                   "world": world.describe(), "quick": args.quick}, f, indent=2, default=str)

    from experiments import partA_world, partB_search, partC_game, partD_llm, partE_eval
    timings = {}
    partB = partC = None
    if "A" not in args.skip:
        t = time.perf_counter(); partA_world.run(world, settings, quick=args.quick); timings["A"] = time.perf_counter() - t
    if "B" not in args.skip:
        t = time.perf_counter(); partB = partB_search.run(world, settings, quick=args.quick); timings["B"] = time.perf_counter() - t
    if "C" not in args.skip:
        t = time.perf_counter(); partC, _tuned = partC_game.run(world, settings, quick=args.quick); timings["C"] = time.perf_counter() - t
    if "D" not in args.skip:
        t = time.perf_counter()
        models = [settings.llm_model, settings.llm_compare_model]
        sig = partD_llm.world_signature(world)
        cache = partD_llm.load_cache()
        have = any(k.startswith(sig) for k in cache.get("runs", {}))
        if args.rerun_llm:
            print("[Part D] querying local Ollama model(s) - this takes a while ...")
            partD_llm.collect(world, models if not args.quick else models[:1], rerun=True,
                              url=settings.llm_url)
        elif not have:
            print("[Part D] no cached LLM runs for THIS parameter set (the cache belongs to the base "
                  "instance). Tables from the base run are kept; add --rerun-llm to query the local "
                  "model for the changed instance (~20-40 min).")
        if args.rerun_llm or have:
            partD_llm.analyse(world, models)
        timings["D"] = time.perf_counter() - t
    if "E" not in args.skip:
        t = time.perf_counter()
        partE_eval.run(world, settings, quick=args.quick, partB=partB, partC=partC)
        timings["E"] = time.perf_counter() - t

    from experiments import report_figures
    report_figures.run()

    if not args.no_report:
        try:
            from report import build_report
            build_report.build()
        except Exception as e:  # the report is a convenience; results are already saved
            print(f"[report] skipped: {e}")

    total = time.perf_counter() - t_start
    print("\n" + "=" * 100)
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()) + f", total={total:.1f}")
    print(f"All tables: {os.path.join(RESULTS_DIR, 'tables')}")
    print(f"All figures: {os.path.join(RESULTS_DIR, 'figures')}")
    print(stamp())
    print("=" * 100)


if __name__ == "__main__":
    main()
