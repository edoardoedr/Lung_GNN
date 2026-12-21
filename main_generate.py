#!/usr/bin/env python
"""Fill the run cache without training (main_train.py with data.source "online" starts the same workers), or
show the random config of one run (GNN_PLAN.md 4).

    python main_generate.py --config configs/generate.json --lungs 'lungs/*' --cache cache --generation gen_v1 \\
        [--workers 2] [--device cuda] [--target 200] [--val ID ...] [--exclude-from TRAIN_CONFIG] [--exclude ID ...]
        [--set key=value ...]
    python main_generate.py --config configs/generate.json --show LUNG_FOLDER SEED
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from eurelaps_gnn import generate
from eurelaps_gnn.config import GenerateConfig, PoolConfig, TrainConfig, load
from eurelaps_gnn.runner import setup_logging, start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the generation settings (GenerateConfig)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--show", nargs=2, metavar=("LUNG_FOLDER", "SEED"))
    ap.add_argument("--lungs", nargs="*", default=[], help="globs of prepared lung folders")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--generation", default="gen_v1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", help="solver.device of the workers (cpu, cuda, cuda:1, mps)")
    ap.add_argument("--python", help="interpreter of the workers (default: this one)")
    ap.add_argument("--target", type=int, default=200, help="runs per lung (0: no limit)")
    ap.add_argument("--val", nargs="*", default=[], help="validation lung ids (their seeds first)")
    ap.add_argument("--val-runs", type=int, default=10)
    ap.add_argument("--exclude-from", metavar="TRAIN_CONFIG", help="leave out its data.exclude lungs")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="ID", help="lung ids left out")
    ap.add_argument("--solver-cache", type=int, default=4,
                    help="lungs whose solver a worker keeps (1 when the runs go breadth-first over many lungs: "
                         "a kept solver holds its GPU memory)")
    a = ap.parse_args(argv)
    gen, raw, base = load(GenerateConfig, a.config, a.set)
    if a.show:
        setup_logging()
        d, cmd = generate.show(gen, a.show[0], int(a.show[1]))
        print(json.dumps(d.to_dict(), indent=2))
        print("\n# reproduce with the FEM (in lung_collapse):\n" + cmd)
        return 0
    if not a.lungs:
        ap.error("--lungs is required (or --show)")
    exclude = list(a.exclude)
    if a.exclude_from:
        exclude += list(load(TrainConfig, a.exclude_from)[0].data.exclude)
    pool = PoolConfig(workers=a.workers, device=a.device, python=a.python, val_runs_per_lung=a.val_runs,
                      target_runs_per_lung=a.target or None, solver_cache=a.solver_cache)
    cache = Path(a.cache).resolve()
    start(cache / a.generation / "_generate", "generate", raw)
    try:
        generate.run(gen, raw, a.lungs, cache, a.generation, pool, a.val, Path.cwd(),
                     cache / a.generation / "_generate" / "logs", exclude)
    except generate.Incomplete as e:
        logging.getLogger("eurelaps_gnn").error("%s", e)
        return 130 if e.interrupted else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
