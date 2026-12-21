"""generate: prepared lungs -> FEM runs in the cache (GNN_PLAN.md 4). main_train.py with data.source "online"
starts the same workers itself; main_generate.py runs them without a training (to pre-fill the cache)."""

import json
import logging
from pathlib import Path

from ..config import strip_comments
from ..data.cache import Cache
from ..data.static import find_lungs
from . import sampling

log = logging.getLogger(__name__)


class Incomplete(RuntimeError):
    """The generator ended before its target: interrupted, a worker failed or lungs short of runs."""

    def __init__(self, message, interrupted=False):
        super().__init__(message)
        self.interrupted = interrupted


def shortfall(cache, folders, val, pool_cfg):
    """{lung_id: (runs, wanted)} of the lungs below the target (validation lungs: val_runs too)."""
    out = {}
    for lung_id in folders:
        want = pool_cfg.target_runs_per_lung or 0
        if lung_id in val:
            want = max(want, pool_cfg.val_runs_per_lung or 0)
        have = len(cache.done_seeds(lung_id))
        if have < want:
            out[lung_id] = (have, want)
    return out


def run(gen_cfg, gen_raw, lung_patterns, cache_dir, generation, pool_cfg, val=(), base_dir=None, log_dir=None,
        exclude=()):
    """Fill the cache with the workers of pool_cfg until every lung has pool_cfg.target_runs_per_lung runs
    (or until stopped). val: lung ids treated as validation lungs (their seeds 0..val_runs-1 first); exclude:
    lung ids left out (a train config's data.exclude). Returns the counts; raises Incomplete (after them) when
    interrupted, when a worker exited with an error or when lungs are short of the target."""
    from .pool import GeneratorPool
    folders = find_lungs(lung_patterns, base_dir, exclude)
    if not folders:
        raise ValueError("no prepared lung matches %s" % lung_patterns)
    if exclude:
        log.info("%d lungs, %d ids excluded", len(folders), len(set(exclude)))
    cache = Cache(cache_dir, generation, strip_comments(gen_raw), folders)
    val = [v for v in val if v in folders]
    train = [k for k in folders if k not in val]
    pool = GeneratorPool(cache, strip_comments(gen_raw), folders, train, val, pool_cfg, log_dir).start()
    interrupted, codes = False, []
    try:
        pool.wait()
    except KeyboardInterrupt:
        interrupted = True
        log.info("interrupted: stopping the workers after their current run")
    finally:
        codes = pool.stop()
    cache.refresh()
    c = cache.counts()
    log.info("cache %s: %d runs (%d failed), %d frames", cache.dir, sum(v["ok"] + v["failed"] for v in c.values()),
             sum(v["failed"] for v in c.values()), sum(v["frames"] for v in c.values()))
    problems = []
    if interrupted:
        problems.append("interrupted")
    bad = [x for x in codes if x != 0]
    if bad:
        problems.append("%d of %d workers exited with an error or were killed (exit codes %s; logs in %s)"
                        % (len(bad), len(codes), bad, pool.log_dir))
    short = shortfall(cache, folders, val, pool_cfg)
    if short:
        ex = ", ".join("%s %d/%d" % (k, *v) for k, v in sorted(short.items())[:5])
        problems.append("%d lungs below the target (%s%s)" % (len(short), ex, ", ..." if len(short) > 5 else ""))
    if problems:
        raise Incomplete("generation %s incomplete: %s" % (generation, "; ".join(problems)), interrupted)
    return c


def show(gen_cfg, lung_folder, seed):
    """The draw of (lung, seed) and the main_predict.py command that reproduces it with the FEM."""
    lung_folder = Path(lung_folder)
    rep = json.loads((lung_folder / "prepare_report.json").read_text())
    d = sampling.draw(gen_cfg.sampling, gen_cfg.seed, lung_folder.name, rep["side"], seed)
    extra = list(gen_cfg.lung_overrides) + ["solver.max_solve_s=%r" % gen_cfg.max_solve_s]
    return d, sampling.predict_command(lung_folder, d, gen_cfg.frames, extra)
