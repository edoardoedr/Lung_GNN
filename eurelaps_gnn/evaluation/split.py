"""main_evaluate.py against "split": each run on the frames of its own split (split.json): "val", the held-out
patients of its training (the frames of its validation: every frame of their seeds 0..val_runs_per_lung-1), or
"train" (a random max_frames of its training lungs' frames: the gap to val = overfitting). The lungs, the cache
generation and its settings are the run's own (config_used_train.json). scripts/eval_frames.py is the same for one
run.

The validation patients chose the best checkpoint (and the experiments), so their error is not a pure test error:
the cohort (against fem / real) is the test.
"""

import json
from pathlib import Path

from ..config import TrainConfig, load
from ..data import generation_settings
from ..data import manifest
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


def split_frames(tcfg, run_dir, which="val", max_frames=None, seed=0, frames=None):
    """(folders, cache, GenerateConfig, items, lung ids) of a run's split `which` (val | train): the frames saved in
    its frames.json (data/manifest.py); a run without one (before 2026-12-21) or whose training runs were not frozen:
    the cache's as they are now. val: the frames it validated on (val_frames; a frames.json of version 1 or none:
    drawn again from its validate.max_samples and seed, as its training did). frames: another frames.json, its validation frames instead of the run's (val only:
    an older network on the frames of a newer one)."""
    split = json.loads((Path(run_dir) / "split.json").read_text())
    d = tcfg.data
    folders = find_lungs(d.lungs, tcfg.base_dir, d.exclude)
    gen, gen_raw = generation_settings(tcfg)
    cache = Cache(tcfg.path(d.cache.dir), d.cache.generation, gen_raw, folders)
    cache.refresh()
    own = Path(run_dir) / manifest.FILE
    if frames is not None:
        if which != "val":
            raise ValueError("frames: only with the split val")
        saved = manifest.read(frames)
    else:
        saved = manifest.read(own) if own.is_file() else None
    wanted = split[which] if frames is None else list(saved["val"])
    ids = [l for l in wanted if l in folders]
    if len(ids) < len(wanted):
        raise FileNotFoundError("%s: %d %s lung(s) of %s not found in data.lungs: %s" % (
            run_dir, len(wanted) - len(ids), which, "split.json" if frames is None else frames,
            ", ".join(sorted(set(wanted) - set(ids)))))
    old = saved is None or saved["version"] == 1                # its validation subset was not saved
    if saved is not None and which == "val":
        items = manifest.val_items(saved, cache)
        if old and frames is None:
            items = manifest.subset(items, tcfg.validate.max_samples, tcfg.seed)
    elif saved is not None and saved[which] is not None:
        items = manifest.items_of(manifest.entries(saved, which, cache))
    elif which == "val":
        items = validation_items(cache, ids, d.generate.val_runs_per_lung, tcfg.validate.max_samples, tcfg.seed)
    else:
        items = manifest.items_of({l: cache.runs(l) for l in ids})
    return folders, cache, gen, manifest.subset(items, max_frames, seed), ids
