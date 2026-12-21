"""The frame set of a training, written once (<run>/frames.json): which runs of which cache generation it may draw
from and its validation frames, so that a resume, an offline evaluation or another architecture uses exactly the
same data while the cache goes on growing.

    {"format": "eurelaps_gnn.frames", "version": 1, "generation": NAME, "created", "selection": {...},
     "train": {lung_id: [[seed, n_frames, time], ...]} | null,      null: not frozen (the runs present at each epoch)
     "val":   {lung_id: [[seed, n_frames, time], ...]},              every frame of these runs
     "signature": {"train", "val"}}

A run is identified by its seed, number of frames and completion time (the cache index's: a run solved again has
another time). No FEM array is copied. Lungs and runs keep their order: the sampling and the signatures depend on it.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
FORMAT = "eurelaps_gnn.frames"
FILE = "frames.json"


class ManifestMismatch(ValueError):
    pass


# ---- descriptors (data/samplers.py) of runs ----
def items_of(entries):
    """Every frame of the runs {lung_id: [RunEntry]}, not mirrored."""
    return [("run", e.path, k, False) for es in entries.values() for e in es for k in range(e.n_frames)]


def subset(items, n, seed=0):
    """At most n of the items, at random, in their order (n None or 0: all)."""
    if not n or len(items) <= n:
        return items
    idx = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return [items[i] for i in sorted(idx)]


def signature(items):
    """A short hash of a frame set (lungs, seeds, frames, mirror): the same as in the results since 2026-12-15. The
    generation is not in it: compare it with generation_of (evaluation/run.py does)."""
    h = hashlib.sha1()
    for it in items:
        h.update(("%s|%s|%d|%d\n" % (Path(it[1]).parent.name, Path(it[1]).stem, it[2], it[3])).encode())
    return h.hexdigest()[:10]


def generation_of(items):
    """The cache generation(s) of the frames: <cache>/<generation>/runs/<lung>/<seed>.npz."""
    return ",".join(sorted({Path(it[1]).parents[2].name for it in items}))


# ---- the file ----
def _table(entries):
    return {l: [[e.seed, e.n_frames, e.time] for e in es] for l, es in entries.items()}


def make(generation, train, val, selection=None):
    """train, val: {lung_id: [RunEntry]} (train None: not frozen)."""
    return dict(format=FORMAT, version=1, generation=generation, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                selection=selection or {}, train=None if train is None else _table(train), val=_table(val),
                signature=dict(train=None if train is None else signature(items_of(train)),
                               val=signature(items_of(val))))


def write(manifest, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(manifest))
    tmp.replace(path)
    return path


def read(path):
    m = json.loads(Path(path).read_text())
    if m.get("format") != FORMAT or m.get("version") != 1:
        raise ValueError("%s: not a %s version 1 file" % (path, FORMAT))
    return m


def entries(manifest, which, cache, lungs=None):
    """{lung_id: [RunEntry]} of the manifest's `which` (train | val) in `cache`, in the file's order (lungs: only
    these); an error if the cache is another generation or a run is gone or was solved again."""
    if manifest["generation"] != cache.generation:
        raise ManifestMismatch("the frame set is of cache generation %s, the cache is %s" % (manifest["generation"],
                                                                                            cache.generation))
    out, bad = {}, []
    for lung, runs in manifest[which].items():
        if lungs is not None and lung not in lungs:
            continue
        have = {(e.seed, e.n_frames, e.time): e for e in cache.runs(lung)}
        out[lung] = [have.get(tuple(r)) for r in runs]
        bad += ["%s/%d" % (lung, r[0]) for r, e in zip(runs, out[lung]) if e is None]
    if bad:
        raise ManifestMismatch("%d run(s) of the frame set are not in %s any more, or were solved again: %s" % (
            len(bad), cache.dir, ", ".join(bad[:5])))
    return out


def for_training(d, cache, train, val, run_dir, resume, source=None):
    """The frame set of a training: (train runs {lung: [RunEntry]} or None when not frozen, val runs). d: DataConfig;
    source: the path of d.cache.frames_from. A resume takes the run's own file; else it is written there."""
    f = Path(run_dir) / FILE
    vr, keep = d.generate.val_runs_per_lung, tuple(d.sampler.keep)
    if resume and f.is_file():
        m = read(f)
        if m["train"] is not None or not d.cache.frozen:
            log.info("frame set: the run's own %s", f)
            return None if m["train"] is None else entries(m, "train", cache), entries(m, "val", cache)
    if source is not None:
        m = read(source)
        if m["train"] is None:
            raise ValueError("data.cache.frames_from %s: it has no training runs (that training was not frozen; "
                             "scripts/freeze_frames.py makes one from its run folder)" % source)
        if set(m["val"]) != set(val):
            raise ManifestMismatch("data.cache.frames_from %s: its validation lungs are not this split's (%d more, %d "
                                   "less): set data.split.val_from / data.lungs as in that run" % (
                                       source, len(set(m["val"]) - set(val)), len(set(val) - set(m["val"]))))
        tr, va = entries(m, "train", cache, set(train)), entries(m, "val", cache)
        absent = [l for l in train if not tr.get(l)]
        if absent:
            log.warning("frame set %s: no run for %d of the %d training lungs (%s ...)", source, len(absent),
                        len(train), absent[0])
        selection = dict(frames_from=str(source))
    else:
        tr = {l: cache.runs(l, keep, d.cache.until, d.cache.max_runs_per_lung) for l in train} if d.cache.frozen else None
        va = {l: [e for e in cache.runs(l) if e.seed < vr] for l in val}
        short = [l for l in val if len(cache.done_seeds(l) & set(range(vr))) < vr]
        if short:
            log.warning("validation set: %d of %d lungs have less than %d runs (%s ...): it stays as it is now", len(short),
                        len(val), vr, short[0])
        selection = dict(until=d.cache.until, max_runs_per_lung=d.cache.max_runs_per_lung, keep=list(keep),
                         val_runs_per_lung=vr)
    m = make(cache.generation, tr, va, selection)
    write(m, f)
    log.info("frame set: %s (train %s, val %d runs [%s])", f,
             "not frozen" if tr is None else "%d runs [%s]" % (sum(map(len, tr.values())), m["signature"]["train"]),
             sum(map(len, va.values())), m["signature"]["val"])
    return tr, va
