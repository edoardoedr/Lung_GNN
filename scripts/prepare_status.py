#!/usr/bin/env python
"""Where a prepare is, from another terminal: per dataset the lungs done / to do, the lung being prepared and for
how long, the ETA, and the failed lungs with the step and the error (main_prepare.py's progress files
<lungs>/_prepare/<dataset>/progress.{json,tsv}).

    python scripts/prepare_status.py /home/jovyan/Dataset_Lungs/GNN/lungs [--watch 30] [--all]

--watch N: refresh every N s (Ctrl-C to stop); --all: every lung, not only the failed ones.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eurelaps_gnn.prepare import hms  # noqa: E402


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def report(root, show_all):
    runs = sorted(root.glob("_prepare/*/progress.json"))
    if not runs:
        print("no progress files in %s/_prepare (main_prepare.py writes them)" % root)
        return
    print("%s  (%s)\n" % (root, time.strftime("%H:%M:%S")))
    print("%-12s %-9s %9s %5s %7s  %-9s %-9s  %s" % ("dataset", "state", "done", "ok", "failed", "elapsed", "ETA",
                                                    "now"))
    failed = []
    for f in runs:
        p = json.loads(f.read_text())
        if p["finished"]:
            state = "finished"
        elif alive(p.get("pid")):
            state = "running"
        else:
            state = "stopped"                      # the process is gone without finishing (killed, crashed)
        now = "-"
        if p.get("current") and state == "running":
            since = time.mktime(time.strptime(p["current_since"], "%Y-%m-%d %H:%M:%S"))
            now = "%s (%s)" % (p["current"], hms(time.time() - since))
        print("%-12s %-9s %4d/%-4d %5d %7d  %-9s %-9s  %s" % (
            p["dataset"], state, p["done"], p["total"], p["ok"], p["failed"], hms(p["elapsed_s"]),
            hms(p["eta_s"]) if state == "running" else "-", now))
        with open(f.parent / "progress.tsv") as t:
            rows = list(csv.DictReader(t, delimiter="\t"))
        failed += [r for r in rows if r["status"] == "failed" or show_all]
    if failed:
        print("\n%s:" % ("lungs" if show_all else "failed lungs"))
        for r in failed:
            print("  %-42s %-7s %-10s %s" % (r["lung_id"], r["status"], r["step"] or "-", r["error"][:110]))
    print("\ndetails: %s/_prepare/<dataset>/logs/prepare.log" % root)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lungs", help="the datasets' output_dir (lungs folder)")
    ap.add_argument("--watch", type=float, default=0, metavar="S")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    root = Path(a.lungs)
    while True:
        if a.watch:
            print("\033[2J\033[H", end="")
        report(root, a.all)
        if not a.watch:
            return 0
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
