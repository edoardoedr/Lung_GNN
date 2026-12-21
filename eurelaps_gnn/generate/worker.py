"""A generator worker: picks the next (lung, seed), solves its random config with the eurelaps_lung FEM (the load
ramp lam = k / frames, warm-started frame to frame), writes the run into the cache (GNN_PLAN.md 4.2, 5b.3).

Run as a process by generate/pool.py (`python -m eurelaps_gnn.generate.worker TASK.json`), so it can use
another interpreter than the training's (the FEM's environment): it talks to the training only through the
cache files.
"""

import json
import logging
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..config import GenerateConfig, build
from ..data.cache import Cache
from . import sampling

log = logging.getLogger(__name__)


class LungSolver:
    """The FEM of one prepared lung, built once and reused for every run of that lung (only the load changes)."""

    def __init__(self, folder, gen, extra_overrides=()):
        from eurelaps_lung.config import load_config
        from eurelaps_lung.fem.fit import make_solver
        from eurelaps_lung.fem.geometry import signed_volume
        from eurelaps_lung.fem.problem import CollapseProblem
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "prepare_report.json").read_text())
        self.base = list(gen.lung_overrides) + list(extra_overrides) + ["solver.max_solve_s=%r" % gen.max_solve_s]
        from ..data.static import require_supported
        cfg = require_supported(load_config(self.folder / "lung.json", self.base), self.folder.name)
        self.problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
        self.solver = make_solver(cfg, self.problem)
        self.sign = float(self.info.get("sign", 1.0))
        self.X_ref, self.tris = self.problem.reference, self.problem.tris
        self.V0 = signed_volume(self.X_ref, self.tris)
        self.wall = self.problem.wall_field() if self.problem.has_wall_field else None
        self.allow = np.asarray(self.problem.wall_field_allow, float)

    def config(self, draw):
        from eurelaps_lung.config import load_config
        from ..data.static import require_supported
        return require_supported(load_config(self.folder / "lung.json", self.base + sampling.overrides(draw)), self.folder.name)

    def run(self, draw, frames):
        """(arrays of the run file, solve stats). A failed frame ends the run; the converged ones are kept."""
        from eurelaps_lung.fem.fit import hilum_position
        from eurelaps_lung.fem.geometry import signed_volume
        from eurelaps_lung.fem.load import LoadModel
        cfg = self.config(draw)
        model = LoadModel(cfg.physics, self.problem, hilum_position(cfg))
        level = model.forward_level()
        s = self.solver
        s.reset()
        if model.has_body:
            s.set_body(model.body_direction)
        s.set_regions(level.labels, level.n_solver)
        x = np.array([draw.q0])
        nu = cfg.physics.nu.value
        s_g = model.slope_of_E(draw.E_Pa)
        rows, status, t0 = [], "ok", time.time()
        before = dict(s.stats())
        for k in range(1, frames + 1):
            lam = k / frames
            Us = s.solve(self.sign * level.q_solver(x) * lam, nu, level.body(x) * lam)
            if Us is None:
                status = "failed"
                break
            U = s.get_state().reshape(-1, 3)
            rep = s.barrier_report(U) or {}
            pen = np.nan
            if self.wall is not None:
                Xs = self.X_ref + Us
                ok = self.wall.inside(Xs)
                pen = float((self.wall(Xs[ok], derivatives=0) - self.allow[ok]).max()) if ok.any() else np.nan
            rows.append(dict(lam=lam, U=U.astype(np.float32), volume_ratio=signed_volume(self.X_ref + Us, self.tris) / self.V0,
                             J_min=rep.get("J_min", np.nan),
                             barrier_active_fraction=rep.get("volume_fraction_active", 0.0),
                             wall_max_penetration_mm=pen))
        after = s.stats()
        stats = {k: v - before.get(k, 0) for k, v in after.items() if isinstance(v, (int, float))}
        stats["elapsed_s"] = round(time.time() - t0, 3)
        n = len(self.problem.nodes)
        col = lambda k, dt=np.float32: np.array([r[k] for r in rows], dt)
        arrays = dict(
            lung_id=np.array(draw.lung_id), seed=np.array(draw.seed), status=np.array(status),
            overrides=np.array(json.dumps(sampling.overrides(draw))),
            q0=np.array(draw.q0), s_g=np.array(s_g), E_Pa=np.array(draw.E_Pa), p0_Pa=np.array(draw.q0 * draw.E_Pa),
            nu=np.array(nu), phi=np.array(float(self.info.get("phi", 0.0))),
            e_ref=np.array(draw.e_ref, np.float32), e_col=np.array(draw.e_col, np.float32),
            turn=np.array(0 if draw.turn == "inflated" else 1, np.int8), position=np.array(draw.position),
            lam=col("lam"), U=np.stack([r["U"] for r in rows]) if rows else np.zeros((0, n, 3), np.float32),
            volume_ratio=col("volume_ratio"), J_min=col("J_min"),
            barrier_active_fraction=col("barrier_active_fraction"),
            wall_max_penetration_mm=col("wall_max_penetration_mm"),
            solver_stats=np.array(json.dumps(stats)))
        return arrays, stats


def _release_device_memory():
    """Give a dropped solver's GPU memory back to the device: torch's caching allocator keeps it otherwise, and
    12 workers going over thousands of lungs of different sizes filled an A100 80GB (2026-12-18, gen_fraction_v1:
    81.0 / 81.9 GB, every worker stalled at its next lung)."""
    import gc
    import sys as _sys
    torch = _sys.modules.get("torch")
    gc.collect()
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


class Generator:
    """The solvers of a worker (an LRU of `solver_cache` lungs) and the run of one (lung, seed)."""

    def __init__(self, gen, lungs, solver_cache=4, extra_overrides=()):
        self.gen, self.lungs, self.cap = gen, {k: Path(v) for k, v in lungs.items()}, max(1, solver_cache)
        self.extra = list(extra_overrides)
        self._solvers = OrderedDict()
        self._side = {}

    def solver(self, lung_id):
        if lung_id in self._solvers:
            self._solvers.move_to_end(lung_id)
        else:
            if len(self._solvers) >= self.cap:
                self._solvers.popitem(last=False)
                _release_device_memory()
            self._solvers[lung_id] = LungSolver(self.lungs[lung_id], self.gen, self.extra)
        return self._solvers[lung_id]

    def side(self, lung_id):
        if lung_id not in self._side:
            self._side[lung_id] = json.loads((self.lungs[lung_id] / "prepare_report.json").read_text())["side"]
        return self._side[lung_id]

    def draw(self, lung_id, seed):
        return sampling.draw(self.gen.sampling, self.gen.seed, lung_id, self.side(lung_id), seed)

    def run(self, lung_id, seed):
        d = self.draw(lung_id, seed)
        arrays, stats = self.solver(lung_id).run(d, self.gen.frames)
        frames = {k: [float(v) for v in arrays[k]] for k in ("volume_ratio", "J_min", "wall_max_penetration_mm")}
        params = dict(d.to_dict(), s_g=float(arrays["s_g"]), overrides=sampling.overrides(d),
                      elapsed_s=stats["elapsed_s"], frames=frames)
        return arrays, params


def next_task(cache, train, val, val_runs, target, rng, stale_s=None):
    """(lung_id, seed) to solve next, None when there is nothing free: the validation lungs' seeds
    0..val_runs-1 first, then the training lung with the fewest runs (done + claimed by a live worker), ties at
    random. A dead worker's claim (cache.claim_alive with stale_s) does not count: its seed is given again and
    claim() takes it over."""
    for lung_id in val:
        taken = cache.done_seeds(lung_id) | cache.claimed(lung_id, stale_s)
        free = [s for s in range(val_runs) if s not in taken]
        if free:
            return lung_id, free[0]
    best = []
    for lung_id in train:
        taken = cache.done_seeds(lung_id) | cache.claimed(lung_id, stale_s)
        if target is not None and len(taken) >= target:
            continue
        best.append((len(taken), rng.random(), lung_id, taken))
    if not best:
        return None
    _, _, lung_id, taken = min(best)
    seed = 0
    while seed in taken:
        seed += 1
    return lung_id, seed


def worker_loop(task):
    """task: dict written by GeneratorPool (cache, generation, generate, lungs, train, val, val_runs, target,
    worker, stop_file, solver_cache, device, threads)."""
    gen = build(GenerateConfig, task["generate"], "generate")
    if task.get("threads"):
        import torch
        torch.set_num_threads(int(task["threads"]))
    extra = ["solver.device=%s" % task["device"]] if task.get("device") else []
    cache = Cache(task["cache"], task["generation"], generate_raw=task["generate"])
    g = Generator(gen, task["lungs"], task.get("solver_cache", 4), extra)
    stop = Path(task["stop_file"]) if task.get("stop_file") else None
    rng = random.Random("%s/%s" % (task["worker"], os.getpid()))
    stale = 2.0 * gen.max_solve_s * gen.frames + 300.0
    parent = os.getppid()                            # the pool's process: gone -> stop (own session, no SIGINT)
    n = 0
    while not (stop is not None and stop.exists()):
        if os.getppid() != parent:
            log.info("worker %s: the generator process is gone: stopping (%d runs)", task["worker"], n)
            break
        cache.refresh()
        t = next_task(cache, task["train"], task["val"], task["val_runs"], task.get("target"), rng, stale)
        if t is None:
            busy = sum(len(cache.claimed(l, stale) - cache.done_seeds(l)) for l in task["train"] + task["val"])
            if busy:                                     # the last runs, solved by others: one may die
                time.sleep(10.0 + rng.random() * 5.0)
                continue
            log.info("worker %s: nothing left to solve (%d runs)", task["worker"], n)
            break
        lung_id, seed = t
        if not cache.claim(lung_id, seed, stale_s=stale):
            time.sleep(0.2 + rng.random() * 0.3)        # another worker has it: no busy loop
            continue
        try:
            try:
                arrays, params = g.run(lung_id, seed)
            except Exception as e:                       # a broken run is recorded, the worker goes on
                log.exception("%s seed %d", lung_id, seed)
                arrays = dict(lung_id=np.array(lung_id), seed=np.array(seed), status=np.array("failed"),
                              lam=np.zeros(0, np.float32), error=np.array(str(e)))
                params = dict(error=str(e))
            cache.write_run(lung_id, seed, arrays, params, task["worker"])
            n += 1
            log.info("worker %s: %s seed %d %s, %d frames, %.1f s", task["worker"], lung_id, seed,
                     str(arrays["status"]), len(arrays["lam"]), params.get("elapsed_s", float("nan")))
        finally:
            cache.release(lung_id, seed)
    return n


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit("usage: python -m eurelaps_gnn.generate.worker TASK.json")
    task = json.loads(Path(argv[0]).read_text())
    from ..runner import setup_logging
    setup_logging(Path(task["log_file"]) if task.get("log_file") else None)
    worker_loop(task)


if __name__ == "__main__":
    main()
