#!/usr/bin/env python
"""A training run -> one model file for main_predict.py and 3D Slicer (eurelaps_gnn/inference/export.py): plain
torch weights (mgn_physicsnemo converted to mgn_torch, transolver to transolver_torch), the feature spec, the
normaliser, the training ranges. The file can be published: no code in it (torch.load weights_only=True), no folders, no
lung names; the sha256 printed is the one to check after a download.

    python scripts/export_model.py RUN_DIR [--checkpoint best|last] [--out FILE] [--keep-type] [--check-lung DIR]

--check-lung: a prepared lung folder on which the converted model is compared with the original (needs PhysicsNeMo:
the server); the export fails above 1e-3 mm. Default output: RUN_DIR/export/<run>_<checkpoint>.pt.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eurelaps_gnn.inference.export import export  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="best", help="best | last (default best)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--keep-type", action="store_true", help="keep the model type (no plain-torch conversion)")
    ap.add_argument("--check-lung", type=Path, help="prepared lung folder: compare converted vs original")
    a = ap.parse_args(argv)
    path, rec = export(a.run_dir.resolve(), a.out, a.checkpoint, to_torch=not a.keep_type, check_lung=a.check_lung)
    print(json.dumps(rec, indent=2, default=str))
    print("written: %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
