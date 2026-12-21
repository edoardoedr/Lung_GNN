"""data: cache + static graphs -> Sample -> Batch (GNN_PLAN.md 5b). The trainer calls only `build_data`."""

import json
import logging
import time
from dataclasses import dataclass

from torch.utils.data import DataLoader

from ..config import GenerateConfig, build, read_json, strip_comments
from . import features, manifest
from .cache import Cache
from .dataset import Collate, GraphDataset
from .normalise import Normaliser
from .samplers import FixedSampler, LoadsSampler, LungBalancedSampler
from .splits import lung_meta, split_lungs
from .static import StaticStore, find_lungs

log = logging.getLogger(__name__)


@dataclass
class DataSetup:
    store: StaticStore              # the lungs in the main process (losses, metrics)
    spec: features.FeatureSpec
    train_loader: DataLoader
    val_loader: DataLoader | None
    train_sampler: object
    cache: Cache | None
    pool: object                    # generate.pool.GeneratorPool or None
    normaliser: Normaliser
    split: dict
    generate: GenerateConfig

    @property
    def frozen(self):
        """The training runs are a fixed set (data.cache.freeze / frames_from)."""
        return getattr(self.train_sampler, "entries", None) is not None

    def counts(self):
        """{lung_id: {ok, failed, frames}} of the runs seen: the frozen set's, or the whole cache's."""
        if not self.frozen:
            return self.cache.counts()
        return {l: dict(ok=sum(e.status == "ok" for e in es), failed=sum(e.status == "failed" for e in es),
                        frames=sum(e.n_frames for e in es)) for l, es in self.train_sampler.entries.items()}

    def set_epoch(self, epoch):
        """Before each epoch: the runs finished meanwhile enter the sampler (not when the frame set is frozen)."""
        new = self.cache.refresh() if self.cache is not None and not self.frozen else 0
        self.train_sampler.set_epoch(epoch)
        return new

    def close(self):
        if self.pool is not None:
            self.pool.stop()
            self.pool = None


def generation_settings(cfg):
    """(GenerateConfig, its raw dict without comments) of a training config (data.generate.config)."""
    raw = strip_comments(read_json(cfg.path(cfg.data.generate.config)))
    return build(GenerateConfig, raw, "generate"), raw


def _loader(ds, sampler, batch, workers, spec_id):
    kw = dict(persistent_workers=True) if workers > 0 else {}
    return DataLoader(ds, batch_size=batch, sampler=sampler, collate_fn=Collate(spec_id), num_workers=workers, **kw)


def build_data(cfg, run_dir, normaliser_state=None):
    """cfg: config.TrainConfig. normaliser_state: a checkpoint's (resume): not refitted."""
    from ..generate.pool import GeneratorPool

    d = cfg.data
    spec = features.get_spec(cfg.features.version)
    folders = find_lungs(d.lungs, cfg.base_dir, d.exclude)
    if not folders:
        raise ValueError("data.lungs: no prepared lung (a folder with static.npz) matches %s" % d.lungs)
    meta = lung_meta(folders)
    previous = json.loads(cfg.path(d.split.val_from).read_text()) if d.split.val_from is not None else None
    train, val, split = split_lungs(meta, d.split, previous)
    f = run_dir / "split.json"
    if normaliser_state is not None and f.is_file():           # resume: the split must be the one trained on
        old = json.loads(f.read_text())
        if (old["train"], old["val"]) != (split["train"], split["val"]):
            raise ValueError("resume of %s: the split changed (data.lungs now matches other lungs?): train %+d, val %+d "
                             "lungs against its split.json" % (run_dir, len(split["train"]) - len(old["train"]),
                                                               len(split["val"]) - len(old["val"])))
    f.write_text(json.dumps(split, indent=2))
    log.info("lungs: %d (%d patients) -> train %d, val %d", len(folders), len({m["patient_id"] for m in meta.values()}),
             len(train), len(val))
    gen, gen_raw = generation_settings(cfg)
    store = StaticStore(folders, d.residual_device_cache, d.static_cache, d.residual_cache)
    phi = {k: json.loads((v / "prepare_report.json").read_text()).get("phi", 0.0) for k, v in folders.items()}

    cache, pool = None, None
    cache_root = cfg.path(d.cache.dir)
    if d.source == "online":
        cache = Cache(cache_root, d.cache.generation, gen_raw, folders)
        pool = GeneratorPool(cache, gen_raw, folders, train, val, d.generate, run_dir / "logs").start()
    elif (cache_root / d.cache.generation / "generation.json").is_file():
        cache = Cache(cache_root, d.cache.generation, gen_raw, folders)
    elif d.source == "cache":
        raise FileNotFoundError("data.source cache: no generation %s" % (cache_root / d.cache.generation))

    try:
        vr = d.generate.val_runs_per_lung
        if cache is not None:
            need_train = 0 if d.source == "loads" else d.warmup.runs_per_lung

            def ready(c):
                return (all(len(c.done_seeds(l) & set(range(vr))) >= vr for l in val)
                        and all(len(c.runs(l, tuple(d.sampler.keep))) >= min(need_train, d.generate.target_runs_per_lung
                                                                             or need_train) for l in train))
            if d.source == "online":
                cache.wait(ready, d.warmup.timeout_s, what="the warm-up runs", alive=pool.alive)
            cache.refresh()
        train_runs = val_runs = None
        if cache is not None:
            train_runs, val_runs = manifest.for_training(
                d, cache, train, val, run_dir, normaliser_state is not None, cfg.path(d.cache.frames_from))
        ds = GraphDataset(folders, spec, gen, d.static_cache)
        if d.source == "loads":
            sampler = LoadsSampler(train, d.steps_per_epoch, d.batch_graphs, gen.frames, cfg.seed, d.augment.mirror,
                                   d.curriculum)
        else:
            sampler = LungBalancedSampler(cache, train, d.steps_per_epoch, d.batch_graphs, d.sampler, phi, cfg.seed,
                                          d.augment.mirror, d.cache.until, d.cache.max_runs_per_lung, train_runs)
        train_loader = _loader(ds, sampler, d.batch_graphs, d.loader_workers, spec.id)
        val_loader = None
        if cache is not None and val:
            items = manifest.subset(manifest.items_of(val_runs), cfg.validate.max_samples, cfg.seed)
            if items:
                val_loader = _loader(ds, FixedSampler(items), d.batch_graphs, d.loader_workers, spec.id)
                log.info("validation set: %d frames of %d lungs (fixed)", len(items), len(val))
        if val_loader is None:
            log.warning("no validation set (no validation lung, or no cached run for them)")

        norm = Normaliser.for_spec(spec)
        if normaliser_state is not None:
            norm.load_state_dict(normaliser_state)
        else:
            norm.fit(_normaliser_batches(ds, cache, train, d, cfg.seed, phi, gen, spec, train_runs))
            log.info("normaliser: %s", norm.summary())
        return DataSetup(store, spec, train_loader, val_loader, sampler, cache, pool, norm, split, gen)
    except BaseException:
        if pool is not None:
            pool.stop()
        raise


def _normaliser_batches(ds, cache, train, d, seed, phi, gen, spec, train_runs=None):
    """Up to data.normaliser_frames frames of the training lungs (main process, no workers)."""
    n = max(1, d.normaliser_frames // d.batch_graphs)
    if d.source == "loads":
        s = LoadsSampler(train, n, d.batch_graphs, gen.frames, seed + 1)
    else:
        s = LungBalancedSampler(cache, train, n, d.batch_graphs, d.sampler, phi, seed + 1, False,
                                d.cache.until, d.cache.max_runs_per_lung, train_runs)
    items = list(s)
    coll = Collate(spec.id)
    t0, last = time.time(), time.time()
    log.info("normaliser: fitting on %d frames", len(items))
    for i in range(0, len(items), d.batch_graphs):
        yield coll([ds[it] for it in items[i:i + d.batch_graphs]])
        done = min(i + d.batch_graphs, len(items))
        if time.time() - last > 30 and done < len(items):
            last = time.time()
            rate = done / (last - t0)
            log.info("normaliser: %d / %d frames (%.0f frames/s, %.0f s left)", done, len(items), rate,
                     (len(items) - done) / rate)
