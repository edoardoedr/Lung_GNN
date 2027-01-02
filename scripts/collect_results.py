#!/usr/bin/env python
"""Every result of some main_evaluate.py evaluations in one CSV (to paste into results/RESULTS.md):

    python scripts/collect_results.py --eval /home/jovyan/Dataset_Lungs/GNN/eval \\
        --runs /home/jovyan/Dataset_Lungs/GNN/runs --names val_v2 cohort_fem_v2 cohort_real_v2 cohort_real_fit_v2 \\
        --out /home/jovyan/Dataset_Lungs/GNN/eval/results_v2.csv

or, without --names, the newest evaluation of each kind (validation, cohort vs FEM, vs real, vs real at the fitted loads)
of every run (evaluations and runs named *smoke* or *check* left out): what scripts/update_results.py runs.

One row per line of, with the column `table` saying which:
    comparison   <eval>/<name>/comparison.csv (a row per run and group)
    lung         <run>/eval/<name>/frames.csv averaged per lung (against fem / split: numeric columns' means,
                 frames = their number, side from the lung id)
    real         <run>/eval/<name>/real.csv (against real: a row per lung, the FEM runs beside)
plus the train status of every run (`table` train: epochs, best and last val error, minutes per epoch and peak GPU
memory from metrics.csv; network, mesh, loss, data, mirror from its config; parameters from its log).
Standard library only.
"""

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

KINDS = (("val_", "val"), ("cohort_fem_", "fem"), ("cohort_real_fit_", "fit"), ("cohort_real_", "real"))
NETS = dict(mgn_physicsnemo="MGN", mgn_torch="MGN", transolver="Transolver", transolver_torch="Transolver",
            geotransolver="GeoTransolver", gino="GINO")
TERMS = dict(data_mse="data", physics_residual="physics", admissibility="adm")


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


def describe(run_dir):
    """The labels of the final table from the run's own config: net, model (fast | fraction), data, loss, mirror; the
    number of parameters from its log."""
    path = run_dir / "config_used_train.json"
    if not path.is_file():
        return {}
    c = json.loads(path.read_text())
    d, p, t = c.get("data", {}), c["model"].get("params", {}), c["model"]["type"]
    fraction = any("lungs_fraction" in str(x) for x in d.get("lungs", []))
    data = "IDC + LUNA16" if any("luna16" in str(x) for x in d.get("lungs", [])) else "IDC"
    k = (d.get("split") or {}).get("train_patients")
    terms = []
    for i, term in enumerate(c.get("loss", {}).get("terms", [])):
        w = term.get("weight", 1.0)
        w = "%g→%g" % (w["from"], w["to"]) if isinstance(w, dict) and "from" in w else "" if w == 1.0 else str(w)
        terms.append((TERMS.get(term["type"], term["type"]) + " " + w).strip())
    out = dict(net="%s %sx%s, %s" % (NETS.get(t, t), p.get("hidden", 128), p.get("blocks", "?"),
                                     "3.5 mm + trees" if fraction else "10 mm"),
               model="fraction" if fraction else "fast", loss=" + ".join(terms),
               data=data + (" fraction (g4/g6/g8)" if fraction else "") + (", %s patients" % k if k else ""),
               mirror="yes" if (d.get("augment") or {}).get("mirror") else "no")
    logs = run_dir / "logs" / "train.log"
    if logs.is_file():
        n = re.findall(r"model \S+: (\d+) parameters", logs.read_text(errors="replace"))
        if n:
            out["parameters"] = n[-1]
    return out


def kind_of(name):
    return next((k for prefix, k in KINDS if name.startswith(prefix)), None)


def skipped(name):
    return "smoke" in name or "check" in name


def newest(eval_dir, runs):
    """{(run, eval name)}: for each run and kind, its newest finished evaluation (its comparison.csv holds the run)."""
    best = {}
    for comp in Path(eval_dir).glob("*/comparison.csv"):
        name = comp.parent.name
        k = kind_of(name)
        if k is None or skipped(name):
            continue
        for run in {r["run"] for r in read_csv(comp)}:
            if skipped(run) or not (Path(runs) / run).is_dir():
                continue
            t = comp.stat().st_mtime
            if (run, k) not in best or t > best[run, k][0]:
                best[run, k] = (t, name)
    return {(run, name) for (run, _), (_, name) in best.items()}


def train_rows(runs):
    out = []
    for d in sorted(p for p in Path(runs).iterdir() if (p / "metrics.csv").is_file()):
        m = read_csv(d / "metrics.csv")
        val = [(int(r["epoch"]), number(r.get("val/nodal_error_mean"))) for r in m]
        val = [(e, v) for e, v in val if v is not None]
        row = dict(run=d.name, epochs=len(m), **describe(d))
        for col, out_col, scale in (("time_s", "minutes_per_epoch", 60.0), ("gpu_peak_gb", "gpu_peak_gb", 1.0)):
            v = [x for x in (number(r.get(col)) for r in m) if x is not None]
            if v:
                row[out_col] = (max(v) if col == "gpu_peak_gb" else statistics.median(v)) / scale
        if val:
            be, bv = min(val, key=lambda t: t[1])
            row.update(best_epoch=be, val_err_best=bv, last_epoch=val[-1][0], val_err_last=val[-1][1])
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval", required=True, help="main_evaluate's output_dir (holds <name>/comparison.csv)")
    ap.add_argument("--runs", required=True, help="the runs folder (<run>/eval/<name>/, <run>/metrics.csv)")
    ap.add_argument("--names", nargs="+", help="evaluation names (the configs' name); default: the newest "
                    "of each kind for every run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [dict(table="train", **r) for r in train_rows(a.runs)]
    keep = None if a.names else newest(a.eval, a.runs)
    for name in a.names or sorted({n for _, n in keep}):
        comp = Path(a.eval) / name / "comparison.csv"
        if comp.is_file():
            rows += [dict(table="comparison", eval=name, **r) for r in read_csv(comp)
                     if keep is None or (r["run"], name) in keep]
        else:
            print("missing %s" % comp)
        for d in sorted(Path(a.runs).iterdir()):
            if keep is not None and (d.name, name) not in keep:
                continue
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
