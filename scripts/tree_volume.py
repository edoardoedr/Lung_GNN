"""Volume of the airway / artery / vein trees inside a lung's FEM mesh, as the fraction model sees them
(eurelaps_lung's structure_grid.fraction_scale at E_ratio 100): to compare tree sets (e.g. VeScan's cut at N
generations against the whole TotalSegmentator trees) on the same mesh without preparing the lung again.

    python scripts/tree_volume.py SETUP_DIR --trees NAME:AIRWAYS,ARTERIES,VEINS [--trees NAME:...] [--voxel-mm 0.75]
                                  [--csv FILE] [--skip-missing]
    python scripts/tree_volume.py --summary FILE      # per tree set: lungs, tree % p5/25/50/75/95, ratio to "whole"

SETUP_DIR: a lung's eurelaps_lung output folder with fem/setup/problem.npz (or the setup folder itself), e.g.
$G/fem_setups_fraction/spie_aapm_CT-Training-BE001_left. Each --trees: a label and the three closed surfaces
(LPS, VTK). Prints per set: lung volume, trees in the mesh [mL] and %, mean stiffness scale, touched tets %.
--csv appends one row per set (setup, set, lung_mL, trees_mL, trees_pct, airways_mL, arteries_mL, veins_mL,
touched_pct); --skip-missing leaves out a set with a missing file (a patient VeScan did not cut) instead of stopping.
The % depends little on the mesh (the trees are rasterised on a voxel_mm grid): the 10 mm setups will do.
"""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setup", nargs="?")
    ap.add_argument("--trees", action="append", default=[], help="NAME:airways,arteries,veins")
    ap.add_argument("--voxel-mm", type=float, default=0.75)
    ap.add_argument("--csv", help="append a row per tree set to this file")
    ap.add_argument("--skip-missing", action="store_true", help="skip a tree set with a missing file")
    ap.add_argument("--summary", help="summarise a --csv file and exit")
    a = ap.parse_args(argv)
    if a.summary:
        return summary(a.summary)
    if not a.setup or not a.trees:
        ap.error("SETUP_DIR and --trees (or --summary FILE)")
    from eurelaps_lung.fem.structure_grid import fraction_scale
    d = Path(a.setup)
    f = next((p for p in (d / "problem.npz", d / "fem" / "setup" / "problem.npz") if p.is_file()), None)
    if f is None:
        sys.exit("no problem.npz in %s or %s/fem/setup" % (d, d))
    z = np.load(f, allow_pickle=True)
    problem = SimpleNamespace(nodes=z["nodes"], tets=z["tets"])
    X, T = np.asarray(z["nodes"], float), np.asarray(z["tets"], np.int64)
    V = np.abs(np.linalg.det(np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2))) / 6.0
    print("%s: %d tets, lung %.0f mL" % (d.name, len(T), V.sum() / 1e3))
    for item in a.trees:
        name, files = item.split(":", 1)
        files = files.split(",")
        if len(files) != 3:
            sys.exit("--trees %s: three files (airways, arteries, veins)" % item)
        gone = [p for p in files if not Path(p).is_file()]
        if gone:
            if a.skip_missing:
                print("  %-12s skipped: missing %s" % (name, ", ".join(gone)))
                continue
            sys.exit("%s: missing %s" % (name, ", ".join(gone)))
        option = dict(voxel_mm=a.voxel_mm, structures={t: dict(file=p, E_ratio=100.0)
                                                       for t, p in zip(("airways", "arteries", "veins"), files)})
        s, info = fraction_scale(problem, option)
        s = np.asarray(s, float)
        trees = ((s - 1) / 99 * V).sum()
        per = ", ".join("%s %.1f" % (t, i["volume_in_mesh_mL"]) for t, i in info.items())
        print("  %-12s trees %6.1f mL  %5.2f %%  mean scale %5.2f  touched %4.1f %%  (%s mL)"
              % (name, trees / 1e3, 100 * trees / V.sum(), (s * V).sum() / V.sum(), 100 * (s > 1).mean(), per))
        if a.csv:
            row = dict(setup=d.name, set=name, lung_mL=round(V.sum() / 1e3, 1), trees_mL=round(trees / 1e3, 2),
                       trees_pct=round(100 * trees / V.sum(), 3), touched_pct=round(100 * (s > 1).mean(), 2),
                       **{"%s_mL" % k: i["volume_in_mesh_mL"] for k, i in info.items()})
            new_file = not Path(a.csv).is_file()
            with open(a.csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                if new_file:
                    w.writeheader()
                w.writerow(row)


COLUMNS = ("setup", "set", "lung_mL", "trees_mL", "trees_pct", "airways_mL", "arteries_mL", "veins_mL", "touched_pct")


def summary(path):
    """Per tree set: lungs, tree % p5/25/50/75/95, veins mL median, and the volume over the same lung's "whole"."""
    rows = list(csv.DictReader(open(path)))
    whole = {r["setup"]: float(r["trees_mL"]) for r in rows if r["set"] == "whole"}
    sets = list(dict.fromkeys(r["set"] for r in rows))
    print("%-10s %6s  %-34s  %-9s  %s" % ("set", "lungs", "trees %  p5 / p25 / p50 / p75 / p95", "veins mL", "/ whole p50"))
    for name in sets:
        rs = [r for r in rows if r["set"] == name]
        pct = np.array([float(r["trees_pct"]) for r in rs])
        q = np.percentile(pct, [5, 25, 50, 75, 95])
        ratio = [float(r["trees_mL"]) / whole[r["setup"]] for r in rs if whole.get(r["setup"])]
        print("%-10s %6d  %5.2f / %5.2f / %5.2f / %5.2f / %5.2f      %7.1f    %s"
              % (name, len(rs), *q, np.median([float(r["veins_mL"]) for r in rs]),
                 "%.2f" % np.median(ratio) if ratio else "-"))


if __name__ == "__main__":
    main()
