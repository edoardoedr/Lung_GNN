"""The frame set of a training, written once (<run>/frames.json): which runs of which cache generation it may draw
from and its validation frames, so that a resume, an offline evaluation or another architecture uses exactly the
same data while the cache goes on growing.

    {"format": "eurelaps_gnn.frames", "version": 2, "generation": NAME, "created", "selection": {...},
     "train": {lung_id: [[seed, n_frames, time], ...]} | null,      null: not frozen (the runs present at each epoch)
     "val":   {lung_id: [[seed, n_frames, time], ...]},              the validation runs
     "val_frames": [[lung_id, seed, frame], ...] | null,            the frames validated (validate.max_samples);
                                                                    null: every frame of the val runs
     "signature":   {"train", "val"},                               signature(): comparable with the results so far
     "fingerprint": {"train", "val"}}                               fingerprint(): + generation and run times

A run is identified by its seed, number of frames and completion time (the cache index's: a run solved again has
another time). No FEM array is copied. Lungs and runs keep their order: the sampling and the signatures depend on it.
Version 1 (2026-12-21) is read: no val_frames (the subset was drawn from the config at each start), no fingerprint.
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from .cache import STATUSES

log = logging.getLogger(__name__)
FORMAT = "eurelaps_gnn.frames"
FILE = "frames.json"
VERSION = 2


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


def fingerprint(items, runs):
    """A hash of a frame set that also tells apart a run solved again (same lung, seed and frames, another completion
    time) and another generation: compare frame sets with it; signature() stays for the results before 2026-12-22.
    runs: {lung_id: [RunEntry]} holding the items' runs, or the Cache they are read from."""
    if hasattr(runs, "runs"):
        runs = {l: runs.runs(l, STATUSES) for l in {Path(it[1]).parent.name for it in items}}
    t = {str(e.path): e.time for es in runs.values() for e in es}
    h = hashlib.sha1()
    for it in items:
        p = Path(it[1])
        h.update(("%s|%s|%s|%d|%d|%r\n" % (p.parents[2].name, p.parent.name, p.stem, it[2], it[3],
                                            t.get(str(p)))).encode())
    return h.hexdigest()[:12]


def generation_of(items):
    """The cache generation(s) of the frames: <cache>/<generation>/runs/<lung>/<seed>.npz."""
    return ",".join(sorted({Path(it[1]).parents[2].name for it in items}))


# ---- the file ----
def _table(entries):
    return {l: [[e.seed, e.n_frames, e.time] for e in es] for l, es in entries.items()}


def make(generation, train, val, selection=None, val_items=None):
    """train, val: {lung_id: [RunEntry]} (train None: not frozen); val_items: the frames validated, descriptors of
    val's runs (None: all of them)."""
    every = items_of(val)
    chosen = every if val_items is None else val_items
    frames = None if chosen == every else [[Path(it[1]).parent.name, int(Path(it[1]).stem), it[2]] for it in chosen]
    tr = None if train is None else items_of(train)
    return dict(format=FORMAT, version=VERSION, generation=generation, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                selection=selection or {}, train=None if train is None else _table(train), val=_table(val),
                val_frames=frames,
                signature=dict(train=None if tr is None else signature(tr), val=signature(chosen)),
                fingerprint=dict(train=None if tr is None else fingerprint(tr, train), val=fingerprint(chosen, val)))


def write(manifest, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(manifest))
    tmp.replace(path)
    return path


def read(path):
    m = json.loads(Path(path).read_text())
    if m.get("format") != FORMAT or m.get("version") not in (1, VERSION):
        raise ValueError("%s: not a %s file of version 1 or %d" % (path, FORMAT, VERSION))
    m.setdefault("val_frames", None)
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


def val_items(manifest, cache, runs=None):
    """The validation frames of the manifest, descriptors in `cache` (runs: its val entries, already looked up)."""
    runs = entries(manifest, "val", cache) if runs is None else runs
    if manifest.get("val_frames") is None:
        return items_of(runs)
    by = {(l, e.seed): e for l, es in runs.items() for e in es}
    out = []
    for lung, seed, k in manifest["val_frames"]:
        e = by.get((lung, seed))
        if e is None or not 0 <= k < e.n_frames:
            raise ManifestMismatch("val_frames: %s seed %d frame %d is not a frame of the validation runs" % (
                lung, seed, k))
        out.append(("run", e.path, k, False))
    return out


def for_training(d, cache, train, val, run_dir, resume, source=None, max_samples=None, seed=0):
    """The frame set of a training: (train runs {lung: [RunEntry]} or None when not frozen, val runs, val frames).
    d: DataConfig; source: the path of d.cache.frames_from; max_samples, seed: validate.max_samples and the training
    seed (a new frame set's random subset of the validation frames). A resume takes the run's own file and keeps its
    validation frames; a frozen run's resume refuses to start without it. Else the file is written there."""
    f = Path(run_dir) / FILE
    vr, keep = d.generate.val_runs_per_lung, tuple(d.sampler.keep)
    if resume and f.is_file():
        m = read(f)
        if m["train"] is None and d.cache.frozen:
            raise ManifestMismatch("resume of %s: its training runs were not frozen (%s): resume it without "
                                   "data.cache.freeze / frames_from, or start a new run" % (run_dir, f))
        log.info("frame set: the run's own %s", f)
        tr = None if m["train"] is None else entries(m, "train", cache)
        va = entries(m, "val", cache)
        if m["val_frames"] is None and m["version"] == 1:
            items = subset(items_of(va), max_samples, seed)          # as at its start: nothing else was saved
        else:
            items = val_items(m, cache, va)
            if m["selection"].get("max_samples", max_samples) != max_samples:
                log.warning("validate.max_samples is %s, the run validated on %d frames (max_samples %s): kept",
                            max_samples, len(items), m["selection"].get("max_samples"))
        return tr, va, items
    if resume and d.cache.freeze and source is None:
        raise ManifestMismatch("resume of %s: no %s, the frame set it froze (it cannot be rebuilt from the cache, "
                               "which may have grown): restore the file" % (run_dir, FILE))
    if resume:
        log.warning("resume of %s without its %s: the frame set is made again%s", run_dir, FILE,
                    " from %s" % source if source is not None else " from the cache as it is now")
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
        if m["val_frames"] is None and m["version"] == 1:
            items = subset(items_of(va), max_samples, seed)
        else:
            items = val_items(m, cache, va)
        selection = dict(frames_from=str(source), max_samples=m["selection"].get("max_samples", max_samples))
    else:
        tr = {l: cache.runs(l, keep, d.cache.until, d.cache.max_runs_per_lung) for l in train} if d.cache.frozen else None
        va = {l: [e for e in cache.runs(l) if e.seed < vr] for l in val}
        short = [l for l in val if len(cache.done_seeds(l) & set(range(vr))) < vr]
        if short:
            log.warning("validation set: %d of %d lungs have less than %d runs (%s ...): it stays as it is now", len(short),
                        len(val), vr, short[0])
        items = subset(items_of(va), max_samples, seed)
        selection = dict(until=d.cache.until, max_runs_per_lung=d.cache.max_runs_per_lung, keep=list(keep),
                         val_runs_per_lung=vr, max_samples=max_samples, seed=seed)
    m = make(cache.generation, tr, va, selection, items)
    write(m, f)
    log.info("frame set: %s (train %s, val %d runs, %d frames [%s])", f,
             "not frozen" if tr is None else "%d runs [%s]" % (sum(map(len, tr.values())), m["signature"]["train"]),
             sum(map(len, va.values())), len(items), m["signature"]["val"])
    return tr, va, items
