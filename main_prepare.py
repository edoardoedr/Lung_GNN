#!/usr/bin/env python
"""Prepare the lungs of one or more datasets: eurelaps_lung config -> lungs/<lung_id>/{lung.json, static.npz,
prepare_report.json} (GNN_PLAN.md 3.1).

    python main_prepare.py --config configs/datasets/<dataset>.json [more configs] [--lungs ID ...] [--set key=value ...]

The console shows one line per lung (progress, result, ETA); everything else (the eurelaps_lung steps, the
tracebacks) goes to <output_dir>/_prepare/<dataset>/logs/prepare.log (--verbose: on the console too). From another
terminal: python scripts/prepare_status.py <output_dir>.
"""

import argparse
import sys

from eurelaps_gnn import prepare
from eurelaps_gnn.config import DatasetConfig, load
from eurelaps_gnn.runner import start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, nargs="+", help="dataset configs, prepared in turn")
    ap.add_argument("--lungs", nargs="*", help="only these lung or patient ids")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="applied to every config")
    ap.add_argument("--verbose", action="store_true", help="the whole log on the console too")
    a = ap.parse_args(argv)
    datasets = [load(DatasetConfig, c, a.set)[:2] for c in a.config]   # every config checked before the first lung
    n_done = n_failed = 0
    for ds, raw in datasets:
        run_dir = ds.path(ds.output_dir) / "_prepare" / ds.name
        start(run_dir, "prepare", raw, brief=not a.verbose)
        done, failed = prepare.run(ds, a.lungs, run_dir)
        n_done, n_failed = n_done + len(done), n_failed + len(failed)
    return 1 if n_failed and not n_done else 0


if __name__ == "__main__":
    sys.exit(main())
