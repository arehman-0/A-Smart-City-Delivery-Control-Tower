"""ONE command for everything.  Chooses the OEL or the semester project:

    python run_all.py                    # the semester project (default)  = run_project.py
    python run_all.py --project --quick  # project, fast pass for a live viva change
    python run_all.py --oel              # the OEL (unchanged pipeline)     = run_oel.py
    python run_all.py --oel --quick --slip 0.5
    python run_all.py --both             # OEL first, then the project

All remaining flags are passed on to the chosen pipeline
(see  python run_project.py --help  and  python run_oel.py --help).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
for _s in (sys.stdout, sys.stderr):        # Windows consoles / redirected logs use cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main():
    argv = sys.argv[1:]
    want_oel = "--oel" in argv or "--both" in argv
    want_project = "--project" in argv or "--both" in argv or not want_oel
    rest = [a for a in argv if a not in ("--oel", "--project", "--both")]
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    if want_oel:
        import run_oel
        sys.argv = [os.path.join(ROOT, "run_oel.py")] + rest
        run_oel.main()
    if want_project:
        import run_project
        run_project.main(rest)


if __name__ == "__main__":
    main()
