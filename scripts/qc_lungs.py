#!/usr/bin/env python
"""Quality control of prepared lungs: one row per lung from its prepare_report.json and static.npz, flags for
the values outside the plausible range of an inflated lung, the lungs that failed, and the patients to look at.
Flags are for a look in Slicer (CT + lobes): nothing is excluded here; exclusions go in the train configs'
data.exclude (lung ids).

    python scripts/qc_lungs.py --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs/*' \
        [--setups /home/jovyan/Dataset_Lungs/GNN/fem_setups] [--csv qc.csv] [--rho 100 300] [--min-volume 1500]

Flags (thresholds from the first 10 public lungs, 2026-12-14: rho 145-235 kg/m3, phi 0.14-0.22; and BE002, an
expiration-like CT: 0.9-1.0 L, rho 400-450, LAA950 0 %):
    density   ct_density outside --rho (a CT not at full inspiration, consolidation, effusion, segmentation)
    small     lung volume below --min-volume mL
    laa       LAA%-950 above --max-laa (a pneumothorax-like CT, emphysema: the ct step's own warning is 40 %)
    merge     lobe-union volume / lobes outside [0.98, 1.05] (a gap or an overlap of the lobes)
    coarse    fewer than --min-nodes nodes
    sign      sign check != +1
Notes (not flags): "(closed at 3 mm)" = the lobe union at the fallback closing (merge.json rejected);
"[tag]" = the dataset config's tags of the lung (prepare_report.json tags, e.g. [emphysema]).
"""

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np


def row(folder):
    r = json.loads((folder / "prepare_report.json").read_text())
    with np.load(folder / "static.npz") as d:
        volume = float(d["vol_node"].sum()) / 1000.0
    m = r.get("merge") or {}
    return dict(lung_id=r["lung_id"], dataset=r.get("dataset"), patient_id=r.get("patient_id"), side=r.get("side"),
                nodes=r["nodes"], tets=r["tets"], volume_mL=round(volume, 1),
                merge_ratio=m.get("volume_ratio"), merge_sigma=m.get("sigma_vox"), merge_closing=m.get("closing_mm"),
                closing_rejected=" ".join("%g" % r["closing_mm"] for r in m.get("rejected") or []),
                tags=" ".join(r.get("tags") or []),
                components=m.get("components_before"),
                rho=r.get("ct_density"), laa950=r.get("ct_emphysema"), phi=r.get("phi"), sign=r.get("sign"),
                sign_check_s=r.get("sign_check_s"))


def flags(x, a):
    f = []
    if x["rho"] is not None and not a.rho[0] <= x["rho"] <= a.rho[1]:
        f.append("density")
    if x["volume_mL"] < a.min_volume:
        f.append("small")
    if x["laa950"] is not None and x["laa950"] > a.max_laa:
        f.append("laa")
    if x["merge_ratio"] is not None and not 0.98 <= x["merge_ratio"] <= 1.05:
        f.append("merge")
    if x["nodes"] < a.min_nodes:
        f.append("coarse")
    if x["sign"] is not None and x["sign"] != 1.0:
        f.append("sign")
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lungs", nargs="+", required=True, help="globs of prepared lung folders")
    ap.add_argument("--setups", help="the setups_dir of kind surfaces: its lungs without a prepared folder = failed")
    ap.add_argument("--csv", help="write the table here")
    ap.add_argument("--rho", nargs=2, type=float, default=[100.0, 300.0], metavar=("LO", "HI"))
    ap.add_argument("--min-volume", type=float, default=1500.0)
    ap.add_argument("--max-laa", type=float, default=40.0)
    ap.add_argument("--min-nodes", type=int, default=500)
    a = ap.parse_args(argv)

    folders = sorted({Path(f) for g in a.lungs for f in glob.glob(g) if (Path(f) / "static.npz").is_file()})
    rows = []
    for f in folders:
        try:
            x = row(f)
        except Exception as e:                       # an unreadable folder is itself a finding
            print("UNREADABLE %s: %s" % (f, e))
            continue
        x["flags"] = flags(x, a)
        rows.append(x)
    if not rows:
        print("no prepared lung in %s" % a.lungs)
        return 1

    print("%-40s %-5s %5s %7s %6s %6s %5s %6s  %s" % ("lung", "side", "nodes", "vol mL", "rho", "LAA950", "phi",
                                                       "merge", "flags"))
    num = lambda v, fmt: "-" if v is None else fmt % v
    for x in rows:
        print("%-40s %-5s %5d %7.0f %6s %6s %5s %6s  %s" % (
            x["lung_id"], x["side"], x["nodes"], x["volume_mL"], num(x["rho"], "%.1f"), num(x["laa950"], "%.1f"),
            num(x["phi"], "%.3f"), num(x["merge_ratio"], "%.3f"),
            " ".join(x["flags"] + (["(closed at %g mm)" % x["merge_closing"]] if x["closing_rejected"] else [])
                     + ["[%s]" % t for t in x["tags"].split()])))

    print()
    for ds in sorted({x["dataset"] for x in rows}):
        d = [x for x in rows if x["dataset"] == ds]
        q = lambda k: np.percentile([x[k] for x in d if x[k] is not None], [5, 50, 95])
        print("%-12s %3d lungs, %3d patients | volume mL p5/50/95 %s | rho %s | phi %s | nodes %s" % (
            ds, len(d), len({x["patient_id"] for x in d}), np.round(q("volume_mL")).astype(int),
            np.round(q("rho")).astype(int), np.round(q("phi"), 3), np.round(q("nodes")).astype(int)))

    failed = []
    if a.setups:
        prepared = {x["lung_id"] for x in rows}
        failed = sorted(p.name for p in Path(a.setups).iterdir() if p.is_dir() and p.name not in prepared)
        print("\n%d lungs set up but not prepared (failed or running): %s" % (len(failed), " ".join(failed) or "-"))

    flagged = [x for x in rows if x["flags"]]
    patients = sorted({x["patient_id"] for x in flagged})
    print("\n%d flagged lungs, %d patients to look at in Slicer: %s" % (len(flagged), len(patients), " ".join(patients) or "-"))
    if patients:
        ids = sorted(x["lung_id"] for x in rows if x["patient_id"] in patients)
        print("if excluded (both lungs of a patient), in the train config: \"exclude\": %s" % json.dumps(ids))

    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for x in rows:
                w.writerow(dict(x, flags=" ".join(x["flags"])))
        print("table: %s" % a.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
