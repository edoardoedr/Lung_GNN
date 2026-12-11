#!/usr/bin/env python
"""Train a surrogate: one experiment = one config (GNN_PLAN.md 9, 15b).

    python main_train.py --config configs/train/exp1_data.json [--set loss.terms.0.weight=1 run_name=x] [--resume]
"""

import argparse
import sys

from eurelaps_gnn import training
from eurelaps_gnn.config import TrainConfig, load
from eurelaps_gnn.runner import start


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/last.pt of the run")
    a = ap.parse_args(argv)
    cfg, raw, _ = load(TrainConfig, a.config, a.set)
    start(cfg.run_dir, "train", raw)
    training.run(cfg, cfg.run_dir, resume=a.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
