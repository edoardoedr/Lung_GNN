#!/usr/bin/env python
"""Trained surrogates on lungs never trained on (the cohort, HD and CZ apart), against the FEM or against the real
collapsed lungs (the config's `against`); or every run on its own validation patients (against "split").

    python main_evaluate.py --config configs/evaluate/cohort_fem.json [--set runs='["/.../runs/exp1_v1"]' ...]
    python main_evaluate.py --config configs/evaluate/cohort_real.json        # prediction vs the real lungs
    python main_evaluate.py --config configs/evaluate/cohort_real_fit.json    # at the FEM fits' loads
    python main_evaluate.py --config configs/evaluate/val.json [--set split=train max_frames=5000]

against "fem" (GNN_PLAN.md 12.1): every frame of the test lungs' runs in a cache generation of their own (made first
by main_generate.py, the training's law); per run <run>/eval/<name>/frames.csv and summary.json, tables (worst
frames, by group, position, q0, frame, lung, distance to the hilum). against "real" (12.2): each patient predicted
as main_predict.py does and compared with its real collapsed lung, the FEM's runs of that patient beside; per run
<run>/eval/<name>/real.csv and summary.json. against "split": each run on its split.json's val (or train) frames,
its own lungs and cache, as scripts/eval_frames.py; same files as fem. Then a comparison of the runs (with output_dir:
<output_dir>/<name>/comparison.csv).
"""

import argparse
import logging
import sys

from eurelaps_gnn.config import EvaluateConfig, load
from eurelaps_gnn.runner import available_cpus, set_threads, setup_logging


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--top", type=int, default=15, help="worst frames listed per run")
    a = ap.parse_args(argv)
    cfg, raw, _ = load(EvaluateConfig, a.config, a.set)
    setup_logging()
    threads = set_threads(cfg.threads or max(1, available_cpus() // 4))
    logging.getLogger("eurelaps_gnn").info("CPU threads %d", threads)
    from eurelaps_gnn.evaluation.run import run
    run(cfg, a.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
