#!/usr/bin/env python
"""Prepare the lungs of a dataset: eurelaps_lung config -> lungs/<lung_id>/{lung.json, static.npz,
prepare_report.json} (GNN_PLAN.md 3.1).

    python main_prepare.py --config configs/datasets/<dataset>.json [--lungs ID ...] [--set key=value ...]
"""

import argparse
import sys

from eurelaps_gnn import prepare
from eurelaps_gnn.config import DatasetConfig, load
from eurelaps_gnn.runner import start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--lungs", nargs="*", help="only these lung or patient ids")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    ds, raw, _ = load(DatasetConfig, a.config, a.set)
    out = ds.path(ds.output_dir)
    start(out / "_prepare" / ds.name, "prepare", raw)
    done, failed = prepare.run(ds, a.lungs)
    return 1 if failed and not done else 0


if __name__ == "__main__":
    sys.exit(main())
