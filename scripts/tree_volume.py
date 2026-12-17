"""Volume of the airway / artery / vein trees inside a lung's FEM mesh, as the fraction model sees them
(eurelaps_lung's structure_grid.fraction_scale at E_ratio 100): to compare tree sets (e.g. VeScan's cut at N
generations against the whole TotalSegmentator trees) on the same mesh without preparing the lung again.

    python scripts/tree_volume.py SETUP_DIR --trees NAME:AIRWAYS,ARTERIES,VEINS [--trees NAME:...] [--voxel-mm 0.75]

SETUP_DIR: a lung's eurelaps_lung output folder with fem/setup/problem.npz (or the setup folder itself), e.g.
$G/fem_setups_fraction/spie_aapm_CT-Training-BE001_left. Each --trees: a label and the three closed surfaces
(LPS, VTK). Prints per set: lung volume, trees in the mesh [mL] and %, mean stiffness scale, touched tets %.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("setup")
    ap.add_argument("--trees", action="append", required=True, help="NAME:airways,arteries,veins")
    ap.add_argument("--voxel-mm", type=float, default=0.75)
    a = ap.parse_args(argv)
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
        option = dict(voxel_mm=a.voxel_mm, structures={t: dict(file=p, E_ratio=100.0)
                                                       for t, p in zip(("airways", "arteries", "veins"), files)})
        s, info = fraction_scale(problem, option)
        s = np.asarray(s, float)
        trees = ((s - 1) / 99 * V).sum()
        per = ", ".join("%s %.1f" % (t, i["volume_in_mesh_mL"]) for t, i in info.items())
        print("  %-12s trees %6.1f mL  %5.2f %%  mean scale %5.2f  touched %4.1f %%  (%s mL)"
              % (name, trees / 1e3, 100 * trees / V.sum(), (s * V).sum() / V.sum(), 100 * (s > 1).mean(), per))


if __name__ == "__main__":
    main()
