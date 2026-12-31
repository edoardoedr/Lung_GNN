#!/usr/bin/env python
"""Every result up to date with one command, on the Mac (VPN on):

    python3 scripts/update_results.py            # collect on the server, download, rewrite the tables
    python3 scripts/update_results.py --dry-run  # only say what is new

1. runs scripts/collect_results.py on the server through `hub` (a temporary
   copy in ~/queues, removed at the end: the clone there may be older): the
   newest finished evaluation of each kind for every run;
2. keeps what results/csv/ does not have yet, in results/csv/results_<date>.csv (never over another file);
3. adds the file, and the runs not listed yet (labels from their configs), to results/runs.json;
4. rewrites the final table of RESULTS.md, PER_PATIENT.md and STATISTICS.md (scripts/results_tables.py).
It only reads on the server (besides those two temporary files). An evaluation done again under the same name is not
"new": give it another name. Standard library only.
"""

import argparse
import csv
import datetime
import json
import subprocess
import tempfile
from pathlib import Path

import results_tables

HERE = Path(__file__).resolve().parent
G = "/home/jovyan/Dataset_Lungs/GNN"


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def hub(*args):
    r = subprocess.run(["hub", *args], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("hub %s: exit %d\n%s%s" % (args[0], r.returncode, r.stdout, r.stderr))
    return r.stdout


def download(folder):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    script, result = "queues/tmp_collect_%s.py" % stamp, "queues/tmp_collect_%s.csv" % stamp
    out = Path(folder) / "collected.csv"
    hub("-p", str(HERE / "collect_results.py"), script)
    try:
        print(hub("-t", "300", "python3 ~/%s --eval %s/eval --runs %s/runs --out ~/%s" % (script, G, G, result)).strip())
        hub("-g", result, str(out))
    finally:
        hub("rm -f ~/%s ~/%s" % (script, result))
    return out


def new_rows(rows, known):
    """The rows of evaluations not known yet, with every training's row (their epochs and costs change); (rows, new)."""
    new = {(r["run"], r["eval"]) for r in rows if r["table"] != "train"} - known
    return [r for r in rows if r["table"] == "train" or (r["run"], r["eval"]) in new], new


def add_runs(cfg, rows, new):
    """The runs of `new` missing from cfg["runs"], after the last one of their model; returns their names."""
    listed, added = {m["run"] for m in cfg["runs"]}, []
    for r in rows:
        if r["table"] != "train" or r["run"] in listed or r["run"] not in {run for run, _ in new}:
            continue
        e = dict(run=r["run"], model=r.get("model") or "fast", net=r.get("net", ""), data=r.get("data", ""),
                 loss=r.get("loss", ""), mirror=r.get("mirror", ""))
        same = [i for i, m in enumerate(cfg["runs"]) if m.get("model", "fast") == e["model"]]
        cfg["runs"].insert(same[-1] + 1 if same else len(cfg["runs"]), e)
        added.append(r["run"])
    return added


def dump(cfg):
    """runs.json with one list item per line."""
    j = lambda x: json.dumps(x, ensure_ascii=False)
    parts = ["  %s: %s" % (j(k), "[\n    " + ",\n    ".join(j(x) for x in v) + "\n  ]" if isinstance(v, list) else j(v))
             for k, v in cfg.items()]
    return "{\n" + ",\n".join(parts) + "\n}\n"


def merge(collected, config, today, dry_run=False):
    cfg = json.loads(config.read_text())
    base = config.parent
    known = {(r["run"], r["eval"]) for f in cfg["files"] for r in rows_of(base / f) if r["table"] != "train"}
    rows, new = new_rows(rows_of(collected), known)
    for run, name in sorted(new):
        print("new: %s, %s" % (run, name))
    seen = {r["run"] for f in cfg["files"] for r in rows_of(base / f) if r["table"] == "train" and r.get("minutes_per_epoch")}
    costs = {r["run"] for r in rows if r["table"] == "train" and r.get("minutes_per_epoch")} \
        & {m["run"] for m in cfg["runs"]} - seen
    if costs:
        print("training costs not collected yet: %s" % ", ".join(sorted(costs)))
    if not new and not costs:
        print("no new evaluation")
        return False
    if dry_run:
        return False
    out = base / "csv" / ("results_%s.csv" % today)
    k = 1
    while out.exists():
        k += 1
        out = base / "csv" / ("results_%s_%d.csv" % (today, k))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg["files"].append("csv/" + out.name)
    for run in add_runs(cfg, rows, new):
        print("added to runs.json: %s (check its labels)" % run)
    config.write_text(dump(cfg))
    print("written: %s" % out)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="only say which evaluations are new")
    ap.add_argument("--csv", help="a collect_results.py CSV already here, instead of asking the server")
    a = ap.parse_args()
    config = HERE.parent / "results" / "runs.json"
    with tempfile.TemporaryDirectory() as d:
        merge(Path(a.csv) if a.csv else download(d), config, datetime.date.today().isoformat(), a.dry_run)
    if not a.dry_run:
        results_tables.write(config)


if __name__ == "__main__":
    main()
