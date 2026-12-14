"""The run cache of a generation (GNN_PLAN.md 4.4): one file per run, written once and atomically by one
worker; an index line per finished run in the worker's own jsonl; claims so that two workers never solve the
same (lung, seed). The training reads it while the workers fill it (data/samplers.py).

    <root>/<generation>/generation.json        the generation law (GenerateConfig) + FEM versions
    <root>/<generation>/lungs.json             lung_id -> folder, hashes of lung.json and problem.npz
    <root>/<generation>/runs/<lung>/<seed>.npz one run
    <root>/<generation>/index/<worker>.jsonl   one line per finished run
    <root>/<generation>/claims/<lung>/<seed>   a worker is solving it
"""

import bisect
import json
import logging
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import strip_comments
from ..versions import fem_versions

log = logging.getLogger(__name__)
STATUSES = ("ok", "failed", "rejected")


@dataclass(order=True)
class RunEntry:
    time: float
    lung_id: str = field(compare=False)
    seed: int = field(compare=False)
    status: str = field(compare=False)
    n_frames: int = field(compare=False)
    path: str = field(compare=False)
    params: dict = field(compare=False, default_factory=dict)


class GenerationMismatch(ValueError):
    pass


class Cache:
    """root, generation: the folder. generate_raw: the GenerateConfig dict (required to create a generation;
    compared with the stored one otherwise). lungs: {lung_id: prepared folder} to register / check."""

    def __init__(self, root, generation, generate_raw=None, lungs=None, check_versions=True):
        self.dir = Path(root) / generation
        self.generation = generation
        gfile = self.dir / "generation.json"
        if gfile.is_file():
            stored = json.loads(gfile.read_text())
            if generate_raw is not None and strip_comments(stored["generate"]) != strip_comments(generate_raw):
                raise GenerationMismatch(
                    "cache generation '%s' was made with other generation settings: use a new generation name "
                    "(stored: %s; given: %s)" % (generation, json.dumps(stored["generate"], sort_keys=True),
                                                 json.dumps(generate_raw, sort_keys=True)))
            if check_versions:
                now = fem_versions()
                for k in ("eurelaps_lung", "rules"):
                    if stored["versions"].get(k) != now.get(k):
                        raise GenerationMismatch("cache generation '%s': %s %s, this environment %s (a new "
                                                 "generation is needed)" % (generation, k, stored["versions"].get(k),
                                                                            now.get(k)))
            self.generate_raw = stored["generate"]
        else:
            if generate_raw is None:
                raise FileNotFoundError("no cache generation %s (give the generation settings to create it)" % self.dir)
            for d in ("runs", "index", "claims"):
                (self.dir / d).mkdir(parents=True, exist_ok=True)
            _write_json(gfile, dict(generation=generation, generate=generate_raw, versions=fem_versions(),
                                    created=time.strftime("%Y-%m-%d %H:%M:%S")))
            self.generate_raw = generate_raw
        if lungs:
            self.register_lungs(lungs)
        self._offsets, self._runs, self._done = {}, {}, {}
        self.refresh()

    # ---- lungs ----
    def register_lungs(self, lungs):
        """Record the lungs (folder, hashes); a known lung whose lung.json or problem.npz changed is refused."""
        f = self.dir / "lungs.json"
        known = json.loads(f.read_text()) if f.is_file() else {}
        changed = False
        for lung_id, folder in lungs.items():
            rep = json.loads((Path(folder) / "prepare_report.json").read_text())
            entry = dict(folder=str(folder), hashes=rep.get("hashes", {}), nodes=rep.get("nodes"))
            if lung_id in known:
                if known[lung_id]["hashes"] != entry["hashes"]:
                    raise GenerationMismatch("lung %s changed since it entered cache generation '%s' (lung.json or "
                                             "problem.npz): a new generation is needed" % (lung_id, self.generation))
            else:
                known[lung_id] = entry
                changed = True
        if changed:
            _write_json(f, known)

    def lungs(self):
        f = self.dir / "lungs.json"
        return json.loads(f.read_text()) if f.is_file() else {}

    # ---- writing (workers) ----
    def run_path(self, lung_id, seed):
        return self.dir / "runs" / lung_id / ("%06d.npz" % seed)

    def _claim_path(self, lung_id, seed):
        return self.dir / "claims" / lung_id / str(seed)

    def claim(self, lung_id, seed, stale_s=None):
        """True if this process now owns (lung, seed); a claim older than stale_s seconds is taken over.
        A run file without its index line (its writer killed between the two: an orphan) is removed once the
        claim is ours and a refresh still misses its line: the writer appends the line before it releases the
        claim, so with the claim in hand a missing line is a dead writer (2026-12-14: one orphan made every
        worker pick that lung, the fewest runs, and fail to claim it, for ever)."""
        path = self.run_path(lung_id, seed)
        if path.is_file() and seed in self.done_seeds(lung_id):
            return False
        p = self._claim_path(lung_id, seed)
        p.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, ("%s %d %.0f" % (socket.gethostname(), os.getpid(), time.time())).encode())
                os.close(fd)
                if path.is_file():
                    self.refresh()
                    if seed in self.done_seeds(lung_id):     # written and indexed meanwhile
                        self.release(lung_id, seed)
                        return False
                    log.warning("run %s/%s has no index line (its writer was killed): removed, solved again",
                                lung_id, seed)
                    path.unlink(missing_ok=True)
                return True
            except FileExistsError:
                if stale_s is None:
                    return False
                try:
                    if time.time() - p.stat().st_mtime < stale_s:
                        return False
                    p.unlink()
                    log.warning("took over a stale claim %s/%s", lung_id, seed)
                except FileNotFoundError:
                    pass
        return False

    def release(self, lung_id, seed):
        try:
            self._claim_path(lung_id, seed).unlink()
        except FileNotFoundError:
            pass

    def claimed(self, lung_id):
        d = self.dir / "claims" / lung_id
        return {int(x) for x in os.listdir(d)} if d.is_dir() else set()

    def write_run(self, lung_id, seed, arrays, params, worker):
        """Write a run (atomic: tmp + rename), then its index line. arrays: the run's npz fields (status,
        lam, U, ...); params: the drawn values and overrides (the index line)."""
        path = self.run_path(lung_id, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".%d.tmp.npz" % os.getpid())
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        line = dict(lung_id=lung_id, seed=int(seed), status=str(arrays["status"]),
                    n_frames=int(len(arrays["lam"])), time=time.time(), path=str(path.relative_to(self.dir)),
                    params=params)
        with open(self.dir / "index" / ("%s.jsonl" % worker), "a") as f:
            f.write(json.dumps(line) + "\n")
        return path

    # ---- reading ----
    def refresh(self):
        """Read the new complete lines of every index file; returns the number of new runs."""
        new = 0
        idx = self.dir / "index"
        for f in sorted(idx.glob("*.jsonl")) if idx.is_dir() else ():
            off = self._offsets.get(f.name, 0)
            with open(f, "rb") as fh:
                fh.seek(off)
                data = fh.read()
            end = data.rfind(b"\n") + 1                      # a line being written is read next time
            for line in data[:end].splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                e = RunEntry(r["time"], r["lung_id"], r["seed"], r["status"], r["n_frames"],
                             str(self.dir / r["path"]), r.get("params", {}))
                done = self._done.setdefault(e.lung_id, set())
                if e.seed in done:
                    continue
                done.add(e.seed)
                bisect.insort(self._runs.setdefault(e.lung_id, []), e)
                new += 1
            self._offsets[f.name] = off + end
        return new

    def done_seeds(self, lung_id):
        return self._done.get(lung_id, set())

    def runs(self, lung_id, keep=("ok", "failed"), until=None, max_runs=None):
        """The finished runs of a lung with a status in `keep` and at least one frame, in completion order."""
        out = [e for e in self._runs.get(lung_id, ()) if e.status in keep and e.n_frames > 0
               and (until is None or e.time <= until)]
        return out[:max_runs] if max_runs is not None else out

    def all_runs(self):
        return [e for v in self._runs.values() for e in v]

    def counts(self):
        """{lung_id: {ok, failed, frames}} of the finished runs."""
        out = {}
        for lung_id, rs in self._runs.items():
            c = out.setdefault(lung_id, dict(ok=0, failed=0, frames=0))
            for e in rs:
                c[e.status] = c.get(e.status, 0) + 1
                c["frames"] += e.n_frames
        return out

    def wait(self, ready, timeout=None, poll=5.0, what="the cache", alive=None):
        """Poll refresh() until ready(self) is true (timeout: seconds, None = forever). alive(): False when the
        writers died (then stop waiting)."""
        t0, last = time.time(), 0.0
        while True:
            self.refresh()
            if ready(self):
                return True
            if alive is not None and not alive():
                raise RuntimeError("waiting for %s: the generator workers stopped (see their logs)" % what)
            if timeout is not None and time.time() - t0 > timeout:
                raise TimeoutError("waiting for %s: not ready after %.0f s" % (what, timeout))
            if time.time() - last > 60:
                log.info("waiting for %s (%d runs so far)", what, len(self.all_runs()))
                last = time.time()
            time.sleep(poll)


def open_run(path):
    """A run file as a dict of arrays."""
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _write_json(path, obj):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)
