#!/usr/bin/env python
"""The trainings of a runs folder at a glance: state, epochs, minutes per epoch, ETA, the last and best
validation errors.

    python scripts/train_status.py RUNS_DIR [--watch S] [--runs GLOB]

State: finished (all epochs), running (its log written in the last 15 min or 2 epochs), stopped (neither: an
error or Ctrl-C; the end of logs/train.log says which).
"""

import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

EPOCH = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) INFO eurelaps_gnn\.training\.trainer: epoch (\d+):")


def hms(s):
    s = int(max(s, 0))
    return "%d:%02d" % (s // 3600, s % 3600 // 60)


def fnum(row, k, fmt="%.2f"):
    try:
        return fmt % float(row[k])
    except (KeyError, TypeError, ValueError):
        return "-"


def run_info(d):
    cfg_f = d / "config_used_train.json"
    if not cfg_f.is_file():
        return None
    raw = json.loads(cfg_f.read_text())
    epochs = (raw.get("optim") or {}).get("epochs", 200)
    log = d / "logs" / "train.log"
    times, last_line = [], ""
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            m = EPOCH.match(line)
            if m:
                times.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp())
            if line.strip():
                last_line = line
    rows = []
    if (d / "metrics.csv").is_file():
        with open(d / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
    done = int(rows[-1]["epoch"]) + 1 if rows else 0
    per = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None
    age = time.time() - log.stat().st_mtime if log.is_file() else None
    if done >= epochs:
        state = "finished"
    elif age is not None and age < max(900, 2 * (per or 0)):
        state = "running"
    else:
        state = "stopped"
    val = [r for r in rows if r.get("val/nodal_error_mean") not in (None, "")]
    best = min(val, key=lambda r: float(r["val/nodal_error_mean"])) if val else None
    return dict(name=d.name, state=state, done=done, epochs=epochs, per=per, rows=rows, val=val, best=best,
                last_line=last_line, eta=(epochs - done) * per if per and state == "running" else None)


def show(root, pattern):
    runs = [r for r in (run_info(d) for d in sorted(Path(root).glob(pattern)) if d.is_dir()) if r]
    print("%s  %s" % (root, time.strftime("%H:%M:%S")))
    print("  %-22s %-9s %9s %7s %7s  %-24s %-24s" % ("run", "state", "epochs", "min/ep", "ETA", "val err last (ep)",
                                                      "val err best (ep)"))
    for r in runs:
        last = r["val"][-1] if r["val"] else None
        fmt = lambda row: ("%s mm, p95 %s (%s)" % (fnum(row, "val/nodal_error_mean"),
                                                   fnum(row, "val/nodal_error_mean_p95", "%.1f"), row["epoch"])
                           if row else "-")
        print("  %-22s %-9s %4d/%-4d %7s %7s  %-24s %-24s" % (
            r["name"], r["state"], r["done"], r["epochs"], "%.1f" % (r["per"] / 60) if r["per"] else "-",
            hms(r["eta"]) if r["eta"] is not None else "-", fmt(last), fmt(r["best"])))
        if r["state"] == "stopped":
            print("      last log line: %s" % r["last_line"][:160])
    if not runs:
        print("  no training run (a folder with config_used_train.json) under %s" % root)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_dir")
    ap.add_argument("--runs", default="*", help="glob of run names (default all)")
    ap.add_argument("--watch", type=float, default=None, help="refresh every S seconds")
    a = ap.parse_args(argv)
    while True:
        show(a.runs_dir, a.runs)
        if not a.watch:
            return 0
        time.sleep(a.watch)
        print()


if __name__ == "__main__":
    raise SystemExit(main())
