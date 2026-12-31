"""The final table, the per-patient tables and the statistics, from the result CSVs of collect_results.py (added by
scripts/update_results.py, or by hand).

    python scripts/results_tables.py [--config results/runs.json]

Reads results/runs.json (the CSVs in results/csv/, in order: a later file replaces an earlier one for the same run
and evaluation kind; the runs of the table; the cohort's reference patients), then writes
    results/PER_PATIENT.md   per evaluation kind, a row per lung and a column per run (and the FEM's), with
                             mean ± SD (median) over all lungs and over the reference patients
    results/STATISTICS.md    paired statistics, mesh quality, cost (scripts/results_stats.py)
    results/RESULTS.md       the final table, between the markers <!-- final-table --> and <!-- /final-table -->

Evaluation kinds, from the eval name: val_* (val), cohort_fem_* (fem), cohort_real_fit_* (fit), cohort_real_* (real).
Per lung: val / fem the nodal error |GNN - FEM| (err_mean) and, when evaluated, the surface ASSD GNN vs FEM
(surface_distance_assd); real / fit the ASSD to the real collapsed lung (assd_mm) and the FEM's of the run's model
(fast: loo_on003 / fitE_on003; fraction: loo_frac100b / fitE_frac100, whichever column the CSV row has). A run's
model is runs.json's "model" (default fast): the per-patient tables are written per model (their FEM column is that
model's), the final table holds every run.
Plain Python (no pandas): runs anywhere.
"""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

import results_stats

FEM_COL = {"real": ("loo_on003_assd_mm", "loo_frac100b_assd_mm"),        # fast, fraction
           "fit": ("fitE_on003_assd_mm", "fitE_frac100_assd_mm")}
MODELS = {"fast": "10 mm, fast model (FEM loo_on003 / fitE_on003)",
          "fraction": "3.5 mm, fraction model (FEM loo_frac100b / fitE_frac100)"}
NET = "MGN 128x15, 10 mm"          # runs.json "net" of a run, when not given


def kind_of(name):
    for prefix, k in (("val_", "val"), ("cohort_fem_", "fem"), ("cohort_real_fit_", "fit"), ("cohort_real_", "real")):
        if name.startswith(prefix):
            return k
    return None


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load(base, files):
    """data {(run, kind): {lung: {metric: value or None (failed)}}}, later files replacing earlier ones, and in a file a
    later evaluation of the same kind; info {(run, kind): the evaluation's means over its frames}; train {run: its
    training's row}."""
    data, info, train = {}, {}, {}
    for f in files:
        found, means = {}, {}
        with open(base / f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["table"] == "train":
                    new = {k: number(r.get(k)) for k in ("epochs", "parameters", "minutes_per_epoch", "gpu_peak_gb")}
                    train.setdefault(r["run"], {}).update({k: v for k, v in new.items() if v is not None})
                    continue
                name = r.get("eval") or ""
                k = kind_of(name)
                if k is None:
                    continue
                if r["table"] == "comparison":
                    if r.get("group") == "all":
                        means[r["run"], k, name] = dict(
                            {c: number(v) for c, v in r.items()}, frames_signature=r.get("frames_signature") or None)
                    continue
                lung = r["lung_id"] + ("_mirrored" if r.get("mirrored") in ("1", "1.0") else "")
                v = dict(patient=r.get("patient_id") or r["lung_id"])
                if k in ("val", "fem") and r["table"] == "lung":
                    v.update(points=number(r.get("err_mean")), assd=number(r.get("surface_distance_assd")))
                elif k in ("real", "fit") and r["table"] == "real":
                    fem = [number(r.get(c)) for c in FEM_COL[k]]
                    fem = [x for x in fem if x is not None]
                    v.update(gnn=number(r.get("assd_mm")), fem=fem[0] if fem else None, error=r.get("error") or "",
                             seconds=number(r.get("seconds")))
                else:
                    continue
                found.setdefault((r["run"], k, name), {})[lung] = v
        data.update({(run, k): per for (run, k, _), per in found.items()})
        info.update({(run, k): m for (run, k, _), m in means.items()})
    return data, info, train


def ms(vals, median=False):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    s = "%.2f" % st.mean(vals) + (" ± %.2f" % st.stdev(vals) if len(vals) > 1 else "")
    return s + (" (%.2f)" % st.median(vals) if median else "")


def real_cells(per, lungs):
    """GNN and FEM ASSD to the real lung on the lungs the network reached (the FEM on the same lungs)."""
    rows = [per[l] for l in lungs if l in per]
    ok = [r for r in rows if r["gnn"] is not None and r["fem"] is not None]
    g, f = ms([r["gnn"] for r in ok], True), ms([r["fem"] for r in ok], True)
    if ok and len(ok) < len(lungs):
        g += ", %d of %d reached" % (len(ok), len(lungs))
        f += ", the same %d" % len(ok)
    return g, f


def final_table(cfg, data):
    ref = cfg["reference_lungs"]
    alln = sorted({l for (r, k), per in data.items() if k in ("fem", "real") for l in per})   # every cohort lung
    out = ["| Model | Network | Data | Loss | Mirror | Val \\|GNN − FEM\\| points | Cohort %d \\|GNN − FEM\\| points "
           "| Val \\|GNN − FEM\\| ASSD | Cohort %d \\|GNN − FEM\\| ASSD | ASSD GNN vs real (cohort %d) "
           "| ASSD FEM vs real (cohort %d) | Cohort %d \\|GNN − FEM\\| points | Cohort %d \\|GNN − FEM\\| ASSD "
           "| ASSD GNN vs real (cohort %d) | ASSD FEM vs real (cohort %d) |" % ((len(ref),) * 4 + (len(alln),) * 4),
           "|" + "---|" * 15]
    for m in cfg["runs"]:
        run = m["run"]
        val, fem = data.get((run, "val"), {}), data.get((run, "fem"), {})
        fem_ref = [fem[l] for l in ref if l in fem]
        g, f = real_cells(data.get((run, "real"), {}), ref)
        ga, fa = real_cells(data.get((run, "real"), {}), alln)
        out.append("| %s |" % " | ".join([
            run, m.get("net", NET), m["data"], m["loss"], m["mirror"],
            ms([v["points"] for v in val.values()]), ms([v["points"] for v in fem_ref]),
            ms([v["assd"] for v in val.values()]), ms([v["assd"] for v in fem_ref]), g, f,
            ms([v["points"] for v in fem.values()]), ms([v["assd"] for v in fem.values()]), ga, fa]))
    out += ["", "References, FEM against the real lungs on the same %d patients (ASSD, mean (median)):" % len(ref), "",
            "| FEM | at the patient's fitted loads | forward, leave-one-out |", "|---|---|---|"]
    out += ["| %s | %s | %s |" % (r["fem"], r["fit"], r["loo"]) for r in cfg["fem_references"]]
    out += ["", "The networks at the fitted loads (same %d, GNN / the FEM fit of its model: fitE_on003, fraction fitE_frac100):" % len(ref), ""]
    out += ["- %s: %s / %s" % ((m["run"],) + real_cells(data.get((m["run"], "fit"), {}), ref))
            for m in cfg["runs"] if (m["run"], "fit") in data]
    return "\n".join(out)


def lung_table(title, runs, data, kind, metric, ref=None, fem=False):
    lungs = sorted({l for r in runs for l in data.get((r, kind), {})})
    if not lungs:
        return ""
    cols = list(runs) + (["FEM"] if fem else [])

    def cell(r, l):
        if r == "FEM":
            vs = [data[(x, kind)][l]["fem"] for x in runs if l in data.get((x, kind), {})]
            vs = [v for v in vs if v is not None]
            return vs[0] if vs else None
        v = data.get((r, kind), {}).get(l)
        if v is None:
            return None
        if metric == "gnn" and v["gnn"] is None and v.get("error"):
            return "fail"
        return v[metric]

    fmt = lambda v: "" if v is None else (v if isinstance(v, str) else "%.2f" % v)
    out = ["### %s" % title, "", "| Lung | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for l in lungs:
        out.append("| %s | %s |" % (l.replace("cohort_", ""), " | ".join(fmt(cell(c, l)) for c in cols)))
    nums = lambda c, ls: [x for x in (cell(c, l) for l in ls) if isinstance(x, float)]
    out.append("| **mean ± SD (median), all** | %s |" % " | ".join(ms(nums(c, lungs), True) for c in cols))
    if ref:
        out.append("| **mean ± SD (median), the %d reference** | %s |" % (
            len(ref), " | ".join(ms(nums(c, [l for l in lungs if l in ref]), True) for c in cols)))
    if not any(isinstance(cell(c, l), float) for c in cols for l in lungs):
        return ""
    return "\n".join(out) + "\n"


def write(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    base = path.parent
    data, info, train = load(base, cfg["files"])
    ref = set(cfg["reference_lungs"])
    parts = ["# Per-patient results", "",
             "Generated by `scripts/results_tables.py` from %s (do not edit by hand). [mm]; the reference patients "
             "are those of the final table in RESULTS.md. \"fail\": the collapse %% not reached." % ", ".join(
                 "`%s`" % f for f in cfg["files"]), ""]
    for model, what in MODELS.items():
        runs = [m["run"] for m in cfg["runs"] if m.get("model", "fast") == model]
        if not runs:
            continue
        parts += ["## %s" % what, ""]
        for title, kind, metric, r, fem in (
                ("Validation, |GNN − FEM| points (nodal error)", "val", "points", None, False),
                ("Validation, |GNN − FEM| ASSD", "val", "assd", None, False),
                ("Cohort, |GNN − FEM| points (nodal error)", "fem", "points", ref, False),
                ("Cohort, |GNN − FEM| ASSD", "fem", "assd", ref, False),
                ("Cohort, ASSD to the real lung, forward with the rule (leave-one-out E)", "real", "gnn", ref, True),
                ("Cohort, ASSD to the real lung, at the fitted loads (fit)", "fit", "gnn", ref, True)):
            t = lung_table(title, runs, data, kind, metric, r, fem)
            if t:
                parts.append(t)
    (base / "PER_PATIENT.md").write_text("\n".join(parts))
    (base / "STATISTICS.md").write_text(results_stats.document(dict(cfg, default_net=NET), data, info, train))
    res = base / "RESULTS.md"
    text = res.read_text()
    a_, b_ = "<!-- final-table -->", "<!-- /final-table -->"
    if a_ in text and b_ in text:
        i, j = text.index(a_) + len(a_), text.index(b_)
        res.write_text(text[:i] + "\n" + final_table(cfg, data) + "\n" + text[j:])
    print("written: %s" % ", ".join(str(base / n) for n in ("RESULTS.md (final table)", "PER_PATIENT.md", "STATISTICS.md")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "results" / "runs.json"))
    write(ap.parse_args().config)


if __name__ == "__main__":
    main()
