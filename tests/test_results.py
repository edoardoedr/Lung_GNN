"""The results scripts (plain Python, no lungs): the statistics against scipy, the patient as the unit, the automatic
collection (newest evaluation of each kind), the merge into runs.json, the tables."""

import csv
import json
import os
import random
import shutil
import sys

import helpers
from helpers import ROOT, TMP

sys.path.insert(0, str(ROOT / "scripts"))
import collect_results  # noqa: E402
import results_stats as rs  # noqa: E402
import results_tables  # noqa: E402
import update_results  # noqa: E402


def test_statistics_against_scipy():
    from scipy import stats
    rng = random.Random(0)
    for n in (5, 9, 16):
        d = [rng.gauss(0.3, 1.0) for _ in range(n)]
        assert abs(rs.wilcoxon(d) - stats.wilcoxon(d, method="exact").pvalue) < 1e-12
        m, h = rs.interval(d)
        lo, hi = stats.ttest_1samp(d, 0).confidence_interval(0.95)
        assert abs(m - h - lo) < 1e-6 and abs(m + h - hi) < 1e-6
    assert rs.wilcoxon([0.0, 0.0]) == 1.0 and rs.wilcoxon([1, 1, 1, 1, 1]) == 2 / 32      # ties
    assert rs.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_patient_is_the_unit():
    per = {"a_left": dict(patient="a", points=1.0), "a_right": dict(patient="a", points=3.0),
           "b_left": dict(patient="b", points=5.0), "c": dict(patient="c", points=None)}
    assert rs.by_patient(per, "points") == {"a": 2.0, "b": 5.0}
    c = rs.paired({"a": 1.0, "b": 2.0, "x": 9.0}, {"a": 2.0, "b": 4.0})
    assert c["n"] == 2 and c["diff"] == -1.5 and c["better"] == 2 and c["half"] is None


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _server(d):
    """A server's runs and evaluations: run "new_gino", validation done twice, a *check* evaluation newer than both."""
    run = d / "runs" / "new_gino"
    _write(run / "metrics.csv", [{"epoch": e, "time_s": 60 * (e + 1), "gpu_peak_gb": 3 + e, "val/nodal_error_mean": 3 - e}
                                 for e in range(3)])
    (run / "config_used_train.json").write_text(json.dumps(dict(
        model=dict(type="gino", params=dict(hidden=32, blocks=4)), data=dict(lungs=["x/lungs/luna16_*"], augment=dict(mirror=True)),
        loss=dict(terms=[dict(type="data_mse", weight=1.0),
                         dict(type="physics_residual", weight={"schedule": "linear", "from": 0.0, "to": 0.1})]))))
    (run / "logs").mkdir()
    (run / "logs" / "train.log").write_text("x INFO y: model gino: 4661105 parameters, device cuda\n")
    for t, (name, err) in enumerate((("val_a", 9.0), ("val_b", 2.0), ("val_frames_check", 7.0))):
        _write(d / "eval" / name / "comparison.csv", [dict(run="new_gino", group="all", frames=10, err_mean=err)])
        _write(run / "eval" / name / "frames.csv", [dict(lung_id="p_left", patient_id="p", err_mean=err),
                                                    dict(lung_id="p_left", patient_id="p", err_mean=err + 1)])
        os.utime(d / "eval" / name / "comparison.csv", (1e9 + t, 1e9 + t))


def test_collect_update_and_tables():
    d = TMP / "results_scripts"
    shutil.rmtree(d, ignore_errors=True)
    _server(d)
    out = d / "auto.csv"
    argv, sys.argv = sys.argv, ["collect", "--eval", str(d / "eval"), "--runs", str(d / "runs"), "--out", str(out)]
    try:
        collect_results.main()
    finally:
        sys.argv = argv
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert {r["eval"] for r in rows if r["table"] != "train"} == {"val_b"}
    t = [r for r in rows if r["table"] == "train"][0]
    assert (t["net"], t["loss"], t["data"], t["mirror"], t["parameters"], float(t["minutes_per_epoch"])) == (
        "GINO 32x4, 10 mm", "data + physics 0→0.1", "IDC + LUNA16", "yes", "4661105", 2.0), t

    res = d / "results"
    (res / "csv").mkdir(parents=True)
    cfg = dict(files=[], reference_lungs=["cohort_x"], fem_references=[], runs=[],
               comparisons=[dict(family="network", question="q", a="new_gino", b="old")])
    (res / "runs.json").write_text(json.dumps(cfg))
    (res / "RESULTS.md").write_text("before\n<!-- final-table -->\n<!-- /final-table -->\nafter\n")
    assert not update_results.merge(out, res / "runs.json", "day", dry_run=True) and not list((res / "csv").iterdir())
    assert update_results.merge(out, res / "runs.json", "day")
    assert not update_results.merge(out, res / "runs.json", "day")                        # nothing new the second time
    cfg = json.loads((res / "runs.json").read_text())
    assert cfg["files"] == ["csv/results_day.csv"] and [m["run"] for m in cfg["runs"]] == ["new_gino"]
    results_tables.write(res / "runs.json")
    text = (res / "RESULTS.md").read_text()
    assert "| new_gino | GINO 32x4, 10 mm | IDC + LUNA16 | data + physics 0→0.1 | yes | 2.50 |" in text
    assert text.startswith("before") and text.endswith("after\n")
    stats = (res / "STATISTICS.md").read_text()
    assert "4.66 M" in stats and "- old: " in stats


def test_shipped_results():
    """results/runs.json: its files exist, every compared run has a training config or results."""
    cfg = json.loads((ROOT / "results" / "runs.json").read_text())
    assert all((ROOT / "results" / f).is_file() for f in cfg["files"])
    known = {m["run"] for m in cfg["runs"]} | {p.stem for p in (ROOT / "configs" / "train").glob("*.json")}
    for q in cfg["comparisons"]:
        assert q["family"] in rs.FAMILIES and {q["a"], q["b"]} <= known, q
    data, _, _ = results_tables.load(ROOT / "results", cfg["files"])
    assert all((m["run"], "val") in data for m in cfg["runs"])


if __name__ == "__main__":
    helpers.run(globals())
