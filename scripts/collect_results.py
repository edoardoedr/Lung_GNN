#!/usr/bin/env python
"""Every result of some main_evaluate.py evaluations in one CSV (to paste into results/RESULTS.md):

    python scripts/collect_results.py --eval /home/jovyan/Dataset_Lungs/GNN/eval \\
        --runs /home/jovyan/Dataset_Lungs/GNN/runs --names val_v2 cohort_fem_v2 cohort_real_v2 cohort_real_fit_v2 \\
        --out /home/jovyan/Dataset_Lungs/GNN/eval/results_v2.csv

One row per line of, with the column `table` saying which:
    comparison   <eval>/<name>/comparison.csv (a row per run and group)
    lung         <run>/eval/<name>/frames.csv averaged per lung (against fem / split: numeric columns' means,
                 frames = their number, side from the lung id)
    real         <run>/eval/<name>/real.csv (against real: a row per lung, the FEM runs beside)
plus the train status of every run (`table` train: epochs, best and last val error from metrics.csv).
Standard library only.
"""

import argparse
import csv
import math
from pathlib import Path


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def per_lung(rows):
    out = {}
    for r in rows:
        out.setdefault(r["lung_id"], []).append(r)
    res = []
    for lung, rs in sorted(out.items()):
        row = dict(lung_id=lung, frames=len(rs), side=lung.rsplit("_", 1)[-1])
        for k in ("patient_id", "dataset", "group"):
            if k in rs[0]:
                row[k] = rs[0][k]
        for k in rs[0]:
            if k in row or k == "lung_id":
                continue
            vals = [number(r.get(k)) for r in rs]
            vals = [v for v in vals if v is not None]
            if vals and len(vals) == len(rs):
                row[k] = sum(vals) / len(vals)
        res.append(row)
    return res


def train_rows(runs):
    out = []
    for d in sorted(p for p in Path(runs).iterdir() if (p / "metrics.csv").is_file()):
        m = read_csv(d / "metrics.csv")
        val = [(int(r["epoch"]), number(r.get("val/nodal_error_mean"))) for r in m]
        val = [(e, v) for e, v in val if v is not None]
        row = dict(run=d.name, epochs=len(m))
        if val:
            be, bv = min(val, key=lambda t: t[1])
            row.update(best_epoch=be, val_err_best=bv, last_epoch=val[-1][0], val_err_last=val[-1][1])
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", required=True, help="main_evaluate's output_dir (holds <name>/comparison.csv)")
    ap.add_argument("--runs", required=True, help="the runs folder (<run>/eval/<name>/, <run>/metrics.csv)")
    ap.add_argument("--names", nargs="+", required=True, help="evaluation names (the configs' name)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [dict(table="train", **r) for r in train_rows(a.runs)]
    for name in a.names:
        comp = Path(a.eval) / name / "comparison.csv"
        if comp.is_file():
            rows += [dict(table="comparison", eval=name, **r) for r in read_csv(comp)]
        else:
            print("missing %s" % comp)
        for d in sorted(Path(a.runs).iterdir()):
            e = d / "eval" / name
            if (e / "frames.csv").is_file():
                rows += [dict(table="lung", eval=name, run=d.name, **r) for r in per_lung(read_csv(e / "frames.csv"))]
            if (e / "real.csv").is_file():
                rows += [dict(table="real", eval=name, run=d.name, **r) for r in read_csv(e / "real.csv")]
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in r.items()})
    kinds = {}
    for r in rows:
        kinds[r["table"]] = kinds.get(r["table"], 0) + 1
    print("%s: %d rows (%s)" % (a.out, len(rows), ", ".join("%s %d" % kv for kv in sorted(kinds.items()))))


if __name__ == "__main__":
    main()
