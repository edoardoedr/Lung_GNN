#!/usr/bin/env python
"""Per-frame errors of a trained model on its own validation (or training) frames: a CSV with a row per frame,
and a summary (the worst frames, by position, q0, lung, distance to the hilum). Test lungs: main_evaluate.py.

    python scripts/eval_frames.py RUN_DIR [--checkpoint best|last|PATH] [--split val|train] [--max-frames N]
                                  [--device D] [--out CSV] [--top K]

RUN_DIR is a training run folder (<output_dir>/<run_name>): its config_used_train.json, split.json and
checkpoints/. The validation frames are the training's (every frame of the validation lungs' seeds
0..val_runs_per_lung-1); --split train: frames of the training lungs' runs (a random --max-frames of them).
The CSV goes to RUN_DIR/eval/frames_<split>_<checkpoint>.csv unless --out.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eurelaps_gnn.config import TrainConfig, load  # noqa: E402
from eurelaps_gnn.data import _loader, generation_settings  # noqa: E402
from eurelaps_gnn.data import features  # noqa: E402
from eurelaps_gnn.data.cache import Cache  # noqa: E402
from eurelaps_gnn.data.dataset import GraphDataset  # noqa: E402
from eurelaps_gnn.data.samplers import FixedSampler, validation_items  # noqa: E402
from eurelaps_gnn.data.static import StaticStore, find_lungs  # noqa: E402
from eurelaps_gnn.evaluation import frames as F  # noqa: E402
from eurelaps_gnn.models.base import load_model  # noqa: E402
from eurelaps_gnn.registry import METRICS  # noqa: E402
from eurelaps_gnn.runner import available_cpus, set_threads  # noqa: E402
from eurelaps_gnn.training.trainer import DTYPES, resolve_device  # noqa: E402


def train_config(run_dir, base):
    """The run's TrainConfig: config_used_train.json with the base folder of the config it came from."""
    raw = json.loads((run_dir / "config_used_train.json").read_text())
    base = base or raw.get("_base_dir")
    if base is None:
        base = ROOT / "configs" / "train"
        print("config_used_train.json has no _base_dir (a run before 2026-12-14): relative paths from %s" % base)
    cfg, _, _ = load(TrainConfig, raw, base_dir=base)
    return cfg


def frame_items(cfg, cache, split, which, max_frames, seed):
    if which == "val":
        items = validation_items(cache, split["val"], cfg.data.generate.val_runs_per_lung)
    else:
        items = [("run", e.path, k, False) for l in split["train"] for e in cache.runs(l, ("ok", "failed"))
                 for k in range(e.n_frames)]
    if max_frames and len(items) > max_frames:
        idx = np.random.default_rng(seed).choice(len(items), max_frames, replace=False)
        items = [items[i] for i in sorted(idx)]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="best", help="best | last | a path (default best)")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--max-frames", type=int, default=None, help="at most this many frames (random; default: all "
                    "for val, 5000 for train)")
    ap.add_argument("--device", default=None, help="default: the run's device (null: cuda > mps > cpu)")
    ap.add_argument("--base", default=None, help="folder of the run's config (relative paths); default: recorded")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)

    run_dir = a.run_dir.resolve()
    cfg = train_config(run_dir, a.base)
    set_threads(cfg.threads or max(1, available_cpus() // 4))
    split = json.loads((run_dir / "split.json").read_text())
    ck = Path(a.checkpoint) if a.checkpoint not in ("best", "last") else run_dir / "checkpoints" / (a.checkpoint + ".pt")
    state = torch.load(ck, map_location="cpu", weights_only=False)
    device, dtype = resolve_device(a.device or cfg.device), DTYPES[cfg.dtype]
    model = load_model(state).to(device, dtype).eval()
    print("%s: epoch %d, %s on %s" % (ck, state.get("epoch", -1), state["model"]["type"], device))

    d = cfg.data
    folders = find_lungs(d.lungs, cfg.base_dir, d.exclude)
    gen, gen_raw = generation_settings(cfg)
    cache = Cache(cfg.path(d.cache.dir), d.cache.generation, gen_raw, folders)
    cache.refresh()
    max_frames = a.max_frames if a.max_frames is not None else (None if a.split == "val" else 5000)
    items = frame_items(cfg, cache, split, a.split, max_frames, cfg.seed)
    if not items:
        raise SystemExit("no %s frame in the cache" % a.split)
    print("%d %s frames of %d lungs" % (len(items), a.split, len(split[a.split])))
    spec = features.FeatureSpec.from_dict(state["model"]["spec"])
    ds = GraphDataset(folders, spec, gen)
    loader = _loader(ds, FixedSampler(items), d.batch_graphs, d.loader_workers, spec.id)
    store = StaticStore(folders)
    metrics = {m: METRICS.build(m if isinstance(m, dict) else {"type": m}, store=store, device=device, dtype=dtype)
               for m in cfg.validate.metrics if (m if isinstance(m, str) else m.get("type")) != "nodal_error"}
    bins = F.NodeBins()
    rows = F.evaluate(model, loader, metrics, store, device, dtype, bins)

    out = F.write_csv(rows, a.out or run_dir / "eval" / ("frames_%s_%s.csv" % (a.split, ck.stem)))
    F.summary(rows, a.top, bins=bins.rows())
    print("\nper-frame table: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
