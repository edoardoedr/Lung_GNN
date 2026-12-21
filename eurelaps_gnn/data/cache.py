"""The run cache of a generation (GNN_PLAN.md 4.4): one file per run, written once and atomically by one
worker; an index line per finished run in the worker's own jsonl; claims so that two workers never solve the
same (lung, seed). The training reads it while the workers fill it (data/samplers.py).

    <root>/<generation>/generation.json        the generation law (GenerateConfig) + FEM versions
    <root>/<generation>/lungs.json             lung_id -> folder, hashes of lung.json and problem.npz (+ their
                                               size / mtime: unchanged files are not read again)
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
from ..versions import fem_versions, file_hash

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


ORDERED = ("collapse", "turn")       # sampling weight tables: their key order decides the draws (sampling._pick)


def _orders(generate_raw):
    """The key order of the sampling weight tables: two dicts equal but ordered differently draw differently."""
    s = (generate_raw or {}).get("sampling") or {}
    return {k: list(s[k]) for k in ORDERED if isinstance(s.get(k), dict)}


def _same_generation(stored, given):
    a, b = strip_comments(stored), strip_comments(given)
    return a == b and _orders(a) == _orders(b)


def lung_files(folder, report):
    """The files a prepared lung was made from: its lung.json and its setup's problem.npz."""
    files = dict(lung_json=Path(folder) / "lung.json")
    if report.get("setup_dir"):
        files["problem"] = Path(report["setup_dir"]) / "problem.npz"
    return files


def _stat(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def current_hashes(folder, report, known=None):
    """{name: hash} and {name: [size, mtime_ns]} of the lung's files as they are now (file_hash, as prepare
    stores them); a file whose size and mtime are those of `known` (an earlier lungs.json entry) is not read
    again (problem.npz: ~16 MB at 3.5 mm, thousands of lungs)."""
    known = known or {}
    hashes, stats = {}, {}
    for name, path in lung_files(folder, report).items():
        if not path.is_file():
            if name in report.get("hashes", {}):
                raise FileNotFoundError("%s: %s is gone (the lung was prepared from it)" % (folder, path))
            continue
        st = _stat(path)
        if known.get("stat", {}).get(name) == st and name in known.get("hashes", {}):
            hashes[name] = known["hashes"][name]
        else:
            hashes[name] = file_hash(path)
        stats[name] = st
    return hashes, stats


class Cache:
    """root, generation: the folder. generate_raw: the GenerateConfig dict (required to create a generation;
    compared with the stored one otherwise). lungs: {lung_id: prepared folder} to register / check."""

    def __init__(self, root, generation, generate_raw=None, lungs=None, check_versions=True):
        self.dir = Path(root) / generation
        self.generation = generation
        gfile = self.dir / "generation.json"
        if gfile.is_file():
            stored = json.loads(gfile.read_text())
            if generate_raw is not None and not _same_generation(stored["generate"], generate_raw):
                raise GenerationMismatch(
                    "cache generation '%s' was made with other generation settings (the order of sampling.%s "
                    "counts: it decides the draws): use a new generation name (stored: %s; given: %s)"
                    % (generation, " / ".join(ORDERED), json.dumps(strip_comments(stored["generate"])),
                       json.dumps(strip_comments(generate_raw))))
            if check_versions:
                now = fem_versions()
                for k in ("eurelaps_lung", "rules"):
                    if stored["versions"].get(k) != now.get(k):
                        raise GenerationMismatch("cache generation '%s': %s %s, this environment %s (a new "
                                                 "generation is needed)" % (generation, k, stored["versions"].get(k),
                                                                            now.get(k)))
                git = stored["versions"].get("eurelaps_lung_git"), now.get("eurelaps_lung_git")
                if git[0] != git[1]:
                    # a warning, not an error: a commit of lung_collapse that leaves the FEM alone (docs, the
                    # GUI, ...) would otherwise stop a generation; a FEM change bumps eurelaps_lung's version
                    log.warning("cache generation '%s' was made with eurelaps_lung at commit %s, this environment "
                                "has %s: if the FEM changed in between, its runs mix two FEMs (a FEM change "
                                "should bump eurelaps_lung's version)", generation, git[0], git[1])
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
        """Record the lungs (folder, hashes); a lung whose lung.json or problem.npz is not the one it was
        prepared from (static.npz stale) or not the one it entered the generation with is refused. The hashes
        are those of the files now, not the prepare report's: an edit after prepare is caught."""
        f = self.dir / "lungs.json"
        known = json.loads(f.read_text()) if f.is_file() else {}
        changed = False
        for lung_id, folder in lungs.items():
            rep = json.loads((Path(folder) / "prepare_report.json").read_text())
            hashes, stats = current_hashes(folder, rep, known.get(lung_id))
            for name, h in rep.get("hashes", {}).items():
                if name in hashes and hashes[name] != h:
                    raise GenerationMismatch("lung %s: %s changed after prepare (static.npz is stale): prepare it "
                                             "again" % (lung_id, lung_files(folder, rep)[name]))
            entry = dict(folder=str(folder), hashes=hashes, nodes=rep.get("nodes"), stat=stats)
            if lung_id in known:
                if {k: v for k, v in known[lung_id]["hashes"].items() if k in hashes} != hashes:
                    raise GenerationMismatch("lung %s changed since it entered cache generation '%s' (lung.json or "
                                             "problem.npz): a new generation is needed" % (lung_id, self.generation))
                if known[lung_id].get("stat") != stats:
                    known[lung_id]["stat"] = stats
                    changed = True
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

    def claim_alive(self, path, stale_s=None):
        """A claim holds unless its owner, a process of this host, is gone (or a zombie), or it is older than
        stale_s seconds (another host's dead worker). An unreadable claim (being written) holds."""
        try:
            text = path.read_text().split()
            age = time.time() - path.stat().st_mtime
        except FileNotFoundError:
            return False
        if stale_s is not None and age >= stale_s:
            return False
        if len(text) >= 2 and text[0] == socket.gethostname() and text[1].isdigit():
            return _process_alive(int(text[1]))
        return True

    def claim(self, lung_id, seed, stale_s=None):
        """True if this process now owns (lung, seed); a claim whose owner on this host is gone, or older than
        stale_s seconds, is taken over (claim_alive).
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
                try:
                    before = p.read_text()
                    if self.claim_alive(p, stale_s):
                        return False
                    if p.read_text() != before:                  # another worker took it over meanwhile
                        return False
                    p.unlink()
                    log.warning("took over a stale claim %s/%s (%s)", lung_id, seed, before.strip())
                except FileNotFoundError:
                    pass
        return False

    def release(self, lung_id, seed):
        try:
            self._claim_path(lung_id, seed).unlink()
        except FileNotFoundError:
            pass

    def claimed(self, lung_id, stale_s=None):
        """The seeds of the lung claimed by a live worker (claim_alive: a dead worker's claim is free again, so
        next_task gives its seed and claim() takes it over)."""
        d = self.dir / "claims" / lung_id
        if not d.is_dir():
            return set()
        return {int(x) for x in os.listdir(d) if x.isdigit() and self.claim_alive(d / x, stale_s)}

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

    def finished(self, lung_id):
        """The runs `counts` counts (ok and failed, those without a converged frame too), in completion order."""
        return [e for e in self._runs.get(lung_id, ()) if e.status in ("ok", "failed")]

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


def _process_alive(pid):
    """False when the process is gone or a zombie (a dead worker not yet reaped by the pool)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        state = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0]
        return state not in ("Z", "X")
    except (OSError, IndexError):
        return True                                   # no /proc (macOS): kill(0) is all there is


def _write_json(path, obj):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)
