"""main_evaluate.py with against "real" (GNN_PLAN.md 12.2): the trained surrogates against the real collapsed
lungs of the test patients (HD, CZ). Each lung with inputs.collapsed is predicted as main_predict.py does
(inference/predict.run: E from the rule or a fit run, q0 searched for the collapse %), into the lung's
output_dir/runs/<run_name>/, with its existing setup only (rebuild=False); eurelaps_lung's write_run computes the
errors against the real lung (ASSD, mean, p95, ...). The FEM runs named in real.fem_runs, already in the lung's
output_dir/runs/, give the FEM's errors beside them (no FEM solve here).

    <run>/eval/<name>/real.csv     a row per lung: the network's errors, the FEM runs', collapse % asked / reached
    <run>/eval/<name>/summary.json means overall and per group
    <output_dir>/<name>/comparison.csv   one row per run and group
"""

import json
import logging
import time

import numpy as np

from . import frames as F

log = logging.getLogger(__name__)

ERRORS = ("assd_mm", "mean_err_mm", "p95_err_mm", "max_err_mm", "target_to_fitted_mm")


def evaluate_run(cfg, run_dir, folders):
    from eurelaps_lung.config import load_config

    from ..data.static import StaticStore
    from ..inference.predict import run as predict
    from ..inference.surrogate import Surrogate
    from .run import check_unseen

    seen = check_unseen(run_dir, StaticStore(folders), list(folders), cfg.allow_training_patients)
    sur = Surrogate.load(run_dir, cfg.device, cfg.checkpoint)
    rc = cfg.real
    run_name = rc.run_name or "gnn_%s_%s" % (cfg.name, run_dir.name)
    rows = []
    for lung_id, folder in folders.items():
        row = dict(lung_id=lung_id, group=F.group_of(lung_id, cfg.groups))
        ec = load_config(folder / "lung.json")
        if ec.collapsed is None:
            log.info("%s: no real collapsed lung (inputs.collapsed): skipped", lung_id)
            continue
        t0 = time.time()
        try:
            s = predict(folder / "lung.json", sur, collapse=rc.collapse, frames=0, run_name=run_name,
                        params=rc.params, from_fit=rc.from_fit, overrides=list(rc.overrides), rebuild=False)
            row.update({k: s.get(k) for k in ERRORS})
            row.update(baseline_assd_mm=s.get("baseline_assd_mm"),
                       real_collapse_percent=100.0 * (1.0 - s["target_volume_ratio"]) if "target_volume_ratio" in s
                       else None, collapse_asked=s["prediction"].get("collapse_asked"),
                       collapse_percent=s["collapse_percent"], q0=s["physics"]["q0"], E_Pa=s["physics"]["E_Pa"],
                       outside_training=len(s.get("outside_training") or []), seconds=round(time.time() - t0, 2),
                       prediction=str(ec.output_dir / "runs" / run_name))
            for r in rc.fem_runs:                       # the FEM's run of the same patient, already there
                f = ec.output_dir / "runs" / r / "summary.json"
                if f.is_file():
                    fs = json.loads(f.read_text())
                    for k in ("assd_mm", "mean_err_mm", "p95_err_mm"):
                        row["%s_%s" % (r, k)] = fs.get(k)
                    row["%s_collapse_percent" % r] = fs.get("collapse_percent")
                else:
                    row["%s_assd_mm" % r] = None
                    log.warning("%s: no FEM run %s (%s)", lung_id, r, f)
        except Exception as e:                          # one lung does not stop the evaluation
            log.exception("%s failed", lung_id)
            row["error"] = str(e).splitlines()[0] if str(e) else type(e).__name__
        rows.append(row)
    if not rows:
        raise ValueError("no test lung with a real collapsed lung (inputs.collapsed) in %s" % cfg.lungs)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (list(rows[0]).index(k) if k in rows[0] else 99, k))
    out = run_dir / "eval" / cfg.name
    F.write_csv([{k: r.get(k) for k in cols} for r in rows], out / "real.csv")
    groups = {g: means([r for r in rows if r["group"] == g], rc.fem_runs) for g in sorted({r["group"] for r in rows})}
    summary = dict(run=str(run_dir), against="real", checkpoint=cfg.checkpoint, real=vars(rc), run_name=run_name,
                   training_lungs_evaluated=seen, overall=means(rows, rc.fem_runs), groups=groups,
                   failed=[r["lung_id"] for r in rows if r.get("error")])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return rows, summary


def means(rows, fem_runs):
    ok = [r for r in rows if not r.get("error")]
    keys = list(ERRORS) + ["baseline_assd_mm"] + ["%s_%s" % (f, k) for f in fem_runs
                                                  for k in ("assd_mm", "mean_err_mm", "p95_err_mm")]
    out = dict(lungs=len(ok), failed=len(rows) - len(ok))
    for k in keys:
        v = [r[k] for r in ok if r.get(k) is not None]
        if v:
            out[k] = float(np.mean(v))
    gap = [abs(r["collapse_percent"] - r["real_collapse_percent"]) for r in ok
           if r.get("real_collapse_percent") is not None]
    if gap:
        out["collapse_gap_points"] = float(np.mean(gap))
    return out


def print_rows(name, rows, fem_runs):
    f = lambda v, p="%.2f": "-" if v is None else p % v
    head = "  %-28s %-4s %6s %6s %6s %8s %8s %8s %8s" % ("lung", "grp", "real %", "pred %", "q0", "ASSD", "mean",
                                                          "p95", "no def.")
    head += "".join(" %16s %6s" % ("%s ASSD" % r, "FEM %") for r in fem_runs)
    print("\n=================== %s against the real collapsed lungs ===================" % name)
    print(head)
    for r in rows:
        if r.get("error"):
            print("  %-28s %-4s FAILED: %s" % (r["lung_id"], r["group"], r["error"][:110]))
            continue
        print("  %-28s %-4s %6s %6s %6s %8s %8s %8s %8s" % (
            r["lung_id"], r["group"], f(r.get("real_collapse_percent"), "%.1f"), f(r.get("collapse_percent"), "%.1f"),
            f(r.get("q0"), "%.3f"), f(r.get("assd_mm")), f(r.get("mean_err_mm")), f(r.get("p95_err_mm")),
            f(r.get("baseline_assd_mm"))) + "".join(" %16s %6s" % (f(r.get("%s_assd_mm" % fr)), f(r.get("%s_collapse_percent" % fr), "%.1f"))
                                         for fr in fem_runs))


def run_real(cfg, top=15):
    """main_evaluate.py, against "real"; returns {run name: summary}."""
    from ..data.static import find_lungs
    from ..inference.predict import require_eurelaps_lung
    from .run import run_folders
    require_eurelaps_lung()                             # before any lung: an old eurelaps_lung fails every one
    folders = find_lungs(cfg.lungs, cfg.base_dir, cfg.exclude)
    if not folders:
        raise ValueError("lungs: no prepared lung (a folder with static.npz) matches %s" % cfg.lungs)
    results, table = {}, []
    for run_dir in run_folders(cfg):
        log.info("=== %s against the real collapsed lungs ===", run_dir.name)
        rows, s = evaluate_run(cfg, run_dir, folders)
        print_rows(run_dir.name, rows, cfg.real.fem_runs)
        results[run_dir.name] = s
        for g, st in [("all", s["overall"])] + sorted(s["groups"].items()):
            table.append(dict(run=run_dir.name, group=g, **st))
    keys = ["lungs", "assd_mm", "mean_err_mm", "p95_err_mm", "baseline_assd_mm", "collapse_gap_points"] + [
        "%s_assd_mm" % r for r in cfg.real.fem_runs]
    print("\n=================== comparison (%s, against the real lungs) ===================" % cfg.name)
    print("  %-22s %-6s " % ("run", "group") + " ".join("%16s" % k.replace("_mm", "") for k in keys))
    for r in table:
        print("  %-22s %-6s " % (r["run"], r["group"]) + " ".join(
            "%16s" % ("-" if r.get(k) is None else ("%d" % r[k] if isinstance(r[k], int) else "%.2f" % r[k]))
            for k in keys))
    if cfg.output_dir:
        out = cfg.path(cfg.output_dir) / cfg.name
        F.write_csv([{k: r.get(k) for k in ["run", "group"] + keys} for r in table], out / "comparison.csv")
        (out / "comparison.json").write_text(json.dumps(results, indent=2, default=str))
        print("\nwritten: %s" % out)
    return results
