"""main_evaluate.py against "split": each run on the frames of its own split (split.json): "val", the held-out
patients of its training (the frames of its validation: every frame of their seeds 0..val_runs_per_lung-1), or
"train" (a random max_frames of its training lungs' frames: the gap to val = overfitting). The lungs, the cache
generation and its settings are the run's own (config_used_train.json). scripts/eval_frames.py is the same for one
run.

The validation patients chose the best checkpoint (and the experiments), so their error is not a pure test error:
the cohort (against fem / real) is the test.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..config import TrainConfig, load
from ..data import generation_settings
from ..data.cache import Cache
from ..data.samplers import validation_items
from ..data.static import find_lungs

ROOT = Path(__file__).resolve().parents[2]


def train_config(run_dir, base=None):
    """The run's TrainConfig: config_used_train.json with the base folder of the config it came from."""
    raw = json.loads((Path(run_dir) / "config_used_train.json").read_text())
    base = base or raw.get("_base_dir")
    if base is None:
        base = ROOT / "configs" / "train"
        print("config_used_train.json has no _base_dir (a run before 2026-12-14): relative paths from %s" % base)
    cfg, _, _ = load(TrainConfig, raw, base_dir=base)
    return cfg


def split_frames(tcfg, run_dir, which="val", max_frames=None, seed=0):
    """(folders, cache, GenerateConfig, items, lung ids) of a run's split `which` (val | train)."""
    split = json.loads((Path(run_dir) / "split.json").read_text())
    d = tcfg.data
    folders = find_lungs(d.lungs, tcfg.base_dir, d.exclude)
    gen, gen_raw = generation_settings(tcfg)
    cache = Cache(tcfg.path(d.cache.dir), d.cache.generation, gen_raw, folders)
    cache.refresh()
    ids = [l for l in split[which] if l in folders]
    if len(ids) < len(split[which]):
        raise FileNotFoundError("%s: %d %s lung(s) of split.json not found in data.lungs: %s" % (
            run_dir, len(split[which]) - len(ids), which, ", ".join(sorted(set(split[which]) - set(ids)))))
    if which == "val":
        items = validation_items(cache, ids, d.generate.val_runs_per_lung)
    else:
        items = [("run", e.path, k, False) for l in ids for e in cache.runs(l, ("ok", "failed"))
                 for k in range(e.n_frames)]
    if max_frames and len(items) > max_frames:
        idx = np.random.default_rng(seed).choice(len(items), max_frames, replace=False)
        items = [items[i] for i in sorted(idx)]
    return folders, cache, gen, items, ids


def signature(items):
    """A short hash of a frame set: two runs with the same signature were evaluated on the same frames."""
    h = hashlib.sha1()
    for it in items:
        h.update(("%s|%s|%d|%d\n" % (Path(it[1]).parent.name, Path(it[1]).stem, it[2], it[3])).encode())
    return h.hexdigest()[:10]
