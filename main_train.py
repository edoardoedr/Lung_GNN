#!/usr/bin/env python
"""Train a surrogate: one experiment = one config (GNN_PLAN.md 9, 15b).

    python main_train.py --config configs/train/exp1_data.json [--set loss.terms.0.weight=1 run_name=x] [--resume]

Where it goes: <output_dir>/<run_name>/ (logs, config_used_train.json, versions.json, split.json, metrics.csv,
checkpoints/); the FEM runs in <data.cache.dir>/<data.cache.generation>/, shared by the runs of one generation.
A run_name already used is refused unless --resume.
"""

import argparse
import logging
import sys

from eurelaps_gnn import training
from eurelaps_gnn.config import TrainConfig, load
from eurelaps_gnn.runner import available_cpus, check_new_run, set_threads, start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt of the run")
    a = ap.parse_args(argv)
    cfg, raw, _ = load(TrainConfig, a.config, a.set)
    check_new_run(cfg.run_dir, a.resume)
    start(cfg.run_dir, "train", dict(raw, _base_dir=str(cfg.base_dir)))   # _base_dir: scripts/eval_frames.py
    cpus = available_cpus()
    threads = set_threads(cfg.threads or max(1, cpus // 4))
    logging.getLogger("eurelaps_gnn").info("CPU threads %d (%d CPUs available)", threads, cpus)
    training.run(cfg, cfg.run_dir, resume=a.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
