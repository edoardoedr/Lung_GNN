"""Samplers: they hold the index (main process) and yield descriptors, not indices (GNN_PLAN.md 5b.1), so the
DataLoader workers never see a stale list while the cache grows.

    ("run", path, frame, mirrored)          a FEM frame of the cache
    ("load", lung_id, seed, lam, mirrored)  a load drawn on the fly, no target (source "loads")
"""

import math

import numpy as np
from torch.utils.data import Sampler

from .manifest import items_of, subset


def frame_ok(entry, k, phi, cfg):
    """A frame passes the optional thresholds of config.SamplerConfig (values from the index line)."""
    fr = entry.params.get("frames") or {}
    if cfg.min_J_margin is not None and "J_min" in fr:
        if not fr["J_min"][k] >= phi + cfg.min_J_margin:
            return False
    if cfg.max_wall_penetration_mm is not None and "wall_max_penetration_mm" in fr:
        if not fr["wall_max_penetration_mm"][k] <= cfg.max_wall_penetration_mm:
            return False
    return True


class LungBalancedSampler(Sampler):
    """Uniform over the lungs with runs, then `recent_fraction` of the draws from the lung's last `recent_runs`
    runs, the rest from all; a frame at random (GNN_PLAN.md 5b.4). One epoch = steps x batch_graphs draws.
    entries: a frozen frame set {lung_id: [RunEntry]} (data/manifest.py) instead of the cache's runs at each epoch."""

    def __init__(self, cache, lung_ids, steps, batch_graphs, cfg, phi=None, seed=0, mirror=False,
                 until=None, max_runs=None, entries=None):
        self.cache, self.lung_ids, self.cfg = cache, list(lung_ids), cfg
        self.steps, self.batch_graphs, self.seed, self.mirror = steps, batch_graphs, seed, mirror
        self.phi = phi or {}
        self.until, self.max_runs = until, max_runs
        self.entries = None if entries is None else {
            l: [e for e in es if e.status in cfg.keep] for l, es in entries.items()}
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.rng = np.random.default_rng((self.seed, epoch))

    def __len__(self):
        return self.steps * self.batch_graphs

    def _runs(self, lung_id):
        if self.entries is not None:
            return self.entries.get(lung_id, [])
        return self.cache.runs(lung_id, tuple(self.cfg.keep), self.until, self.max_runs)

    def __iter__(self):
        lungs = [l for l in self.lung_ids if self._runs(l)]
        if not lungs:
            raise RuntimeError("no run in the cache for the training lungs")
        rng, c = self.rng, self.cfg
        for _ in range(len(self)):
            for _attempt in range(100):
                lung = lungs[rng.integers(len(lungs))]
                runs = self._runs(lung)
                pool = runs[-c.recent_runs:] if rng.random() < c.recent_fraction else runs
                e = pool[rng.integers(len(pool))]
                k = int(rng.integers(e.n_frames))
                if frame_ok(e, k, self.phi.get(lung, 0.0), c):
                    break
            mirrored = bool(self.mirror and rng.random() < 0.5)
            yield ("run", e.path, k, mirrored)


class FixedSampler(Sampler):
    """A fixed list of descriptors (the validation set)."""

    def __init__(self, items):
        self.items = list(items)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)


def validation_items(cache, val_ids, val_runs, max_samples=None, seed=0):
    """Every frame of the validation lungs' seeds 0..val_runs-1 (the same set for every experiment of a
    generation, GNN_PLAN.md 5b.3)."""
    return subset(items_of({l: [e for e in cache.runs(l) if e.seed < val_runs] for l in val_ids}), max_samples, seed)


class LoadsSampler(Sampler):
    """Loads drawn on the fly for physics-only training (source "loads"): uniform over the lungs, a new run seed
    per draw (beyond any cached seed), lam = k / frames up to the curriculum's maximum."""

    def __init__(self, lung_ids, steps, batch_graphs, frames, seed=0, mirror=False, curriculum=None):
        self.lung_ids, self.steps, self.batch_graphs = list(lung_ids), steps, batch_graphs
        self.frames, self.seed, self.mirror, self.curriculum = frames, seed, mirror, curriculum
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.rng = np.random.default_rng((self.seed, 7, epoch))

    def lam_max(self):
        c = (self.curriculum or {}).get("lam")
        if not c:
            return 1.0
        e0, e1 = c["epochs"]
        t = min(max((self.epoch - e0) / max(e1 - e0, 1), 0.0), 1.0)
        return float(c["from"] + t * (c["to"] - c["from"]))

    def __len__(self):
        return self.steps * self.batch_graphs

    def __iter__(self):
        rng, top = self.rng, self.lam_max()
        kmax = max(1, int(math.floor(top * self.frames + 1e-9)))
        base = 1_000_000 + self.epoch * len(self)
        for i in range(len(self)):
            lung = self.lung_ids[rng.integers(len(self.lung_ids))]
            lam = int(rng.integers(1, kmax + 1)) / self.frames
            yield ("load", lung, base + i, lam, bool(self.mirror and rng.random() < 0.5))
