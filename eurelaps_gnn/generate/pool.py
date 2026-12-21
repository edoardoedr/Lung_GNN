"""The generator workers as processes (GNN_PLAN.md 5b.1, 5b.7): started by the training (data.source "online")
or by main_generate.py, stopped by a stop file (they finish the run in progress) or, after a grace time, killed.
"""

import json
import logging
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ..runner import available_cpus

log = logging.getLogger(__name__)


class GeneratorPool:
    """cache: data.cache.Cache (already created with the generation settings); generate_raw: the GenerateConfig
    dict; lungs: {lung_id: folder}; train / val: lung ids; pool: config.PoolConfig."""

    def __init__(self, cache, generate_raw, lungs, train, val, pool, log_dir=None):
        self.cache, self.generate_raw, self.pool = cache, generate_raw, pool
        self.lungs = {k: str(v) for k, v in lungs.items()}
        self.train, self.val = list(train), list(val)
        self.id = uuid.uuid4().hex[:8]
        self.dir = cache.dir / "pools" / self.id
        self.log_dir = Path(log_dir) if log_dir else self.dir
        self.stop_file = self.dir / "stop"
        self.procs = []

    def start(self):
        if not self.train and not self.val:
            raise ValueError("generator pool: no lungs")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        n = max(1, int(self.pool.workers))
        threads = self.pool.threads or max(1, available_cpus() // n)
        python = self.pool.python or sys.executable
        for i in range(n):
            worker = "%s_%d" % (self.id, i)
            task = dict(cache=str(self.cache.dir.parent), generation=self.cache.generation,
                        generate=self.generate_raw, lungs=self.lungs, train=self.train, val=self.val,
                        val_runs=self.pool.val_runs_per_lung, target=self.pool.target_runs_per_lung,
                        worker=worker, stop_file=str(self.stop_file), solver_cache=self.pool.solver_cache,
                        device=self.pool.device, threads=threads,
                        log_file=str(self.log_dir / ("generator_%s.log" % worker)))
            tf = self.dir / ("task_%d.json" % i)
            tf.write_text(json.dumps(task, indent=2))
            out = open(self.log_dir / ("generator_%s.out" % worker), "a")
            # own session: the terminal's Ctrl-C reaches the generator only, which stops the workers through
            # the stop file after their current run (a worker interrupted between its run file and its index
            # line left an orphan, 2026-12-14)
            self.procs.append(subprocess.Popen([python, "-m", "eurelaps_gnn.generate.worker", str(tf)],
                                               stdout=out, stderr=subprocess.STDOUT, env=_env(),
                                               start_new_session=True))
        log.info("generator pool %s: %d workers (%s), threads %d, logs in %s", self.id, n, python, threads,
                 self.log_dir)
        return self

    def alive(self):
        return any(p.poll() is None for p in self.procs)

    def status(self):
        return dict(pool=self.id, workers=len(self.procs), alive=sum(p.poll() is None for p in self.procs),
                    exit_codes=[p.poll() for p in self.procs])

    def stop(self, grace_s=None):
        """Ask the workers to stop after their current run; kill them after grace_s (default: one run time
        bound from the generation settings, at most 1 h). Returns the workers' exit codes (None: killed here)."""
        if not self.procs:
            return []
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.touch()
        if grace_s is None:
            g = self.generate_raw
            grace_s = min(3600.0, float(g.get("max_solve_s", 60)) * int(g.get("frames", 10)) + 60.0)
        t0 = time.time()
        while self.alive() and time.time() - t0 < grace_s:
            time.sleep(1.0)
        codes = [p.poll() for p in self.procs]
        for p in self.procs:
            if p.poll() is None:
                log.warning("generator worker pid %d killed after %.0f s", p.pid, grace_s)
                p.kill()
        for p in self.procs:
            p.wait()
        log.info("generator pool %s stopped", self.id)
        self.procs = []
        return codes

    def wait(self):
        for p in self.procs:
            p.wait()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


def _env():
    """The workers import this package from the same source tree."""
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
