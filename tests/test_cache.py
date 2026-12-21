"""data/cache.py: claims, atomic writes, the index read while written, the reuse rules (GNN_PLAN.md 4.4);
data/splits.py (by patient); data/samplers.py (balance, recency, descriptors). No FEM: synthetic runs."""

import json
import os
import multiprocessing as mp
import shutil

import numpy as np

import helpers
from helpers import TMP

from eurelaps_gnn.config import SamplerConfig, SplitConfig
from eurelaps_gnn.data.cache import Cache, GenerationMismatch
from eurelaps_gnn.data.samplers import LungBalancedSampler, validation_items
from eurelaps_gnn.data.splits import split_lungs

GEN = dict(frames=2, max_solve_s=10, seed=0)


def _fake_lung(root, lung_id, h="h1"):
    """A prepared lung: lung.json and a setup's problem.npz (contents h), the report with their hashes."""
    from eurelaps_gnn.versions import file_hash
    d = root / lung_id
    setup = d / "setup"
    setup.mkdir(parents=True, exist_ok=True)
    (d / "lung.json").write_text(json.dumps(dict(lung=h)))
    (setup / "problem.npz").write_text(h)
    (d / "prepare_report.json").write_text(json.dumps(dict(
        hashes=dict(lung_json=file_hash(d / "lung.json"), problem=file_hash(setup / "problem.npz")),
        nodes=4, setup_dir=str(setup))))
    return d


def _arrays(n_frames=2, status="ok"):
    return dict(status=np.array(status), lam=np.linspace(0.5, 1, n_frames).astype(np.float32),
                U=np.zeros((n_frames, 4, 3), np.float32))


def _fresh(name):
    d = TMP / "cache_tests" / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    return d


def test_claims_and_index():
    root = _fresh("claims")
    lungs = {"L1": _fake_lung(root / "lungs", "L1")}
    c1 = Cache(root / "cache", "g", GEN, lungs)
    c2 = Cache(root / "cache", "g", GEN)                     # a second process on the same generation
    assert c1.claim("L1", 0) and not c2.claim("L1", 0)
    assert c2.claimed("L1") == {0}
    c1.write_run("L1", 0, _arrays(), dict(E_Pa=1.0), "w1")
    c1.release("L1", 0)
    assert not c2.claim("L1", 0)                             # done: never claimed again (claim read the line)
    # a line being written is not read until complete
    with open(c1.dir / "index" / "w2.jsonl", "a") as f:
        f.write('{"lung_id": "L1", "seed": 1')
    assert c2.refresh() == 0 and [e.seed for e in c2.runs("L1")] == [0]
    with open(c1.dir / "index" / "w2.jsonl", "a") as f:
        f.write(', "status": "failed", "n_frames": 1, "time": 1e12, "path": "runs/L1/000001.npz"}\n')
    assert c2.refresh() == 1 and [e.seed for e in c2.runs("L1")] == [0, 1]
    assert c2.counts()["L1"] == dict(ok=1, failed=1, frames=3)
    # stale claims are taken over
    assert c1.claim("L1", 5)
    assert not c2.claim("L1", 5, stale_s=3600) and c2.claim("L1", 5, stale_s=-1)


def test_orphan_run():
    """A run file without its index line (its writer killed between the two) is removed by the next claim and
    solved again; a run being written (claimed) or indexed is not touched; next_task + claim do not spin on it."""
    import random
    from eurelaps_gnn.generate.worker import next_task
    root = _fresh("orphan")
    lungs = {"L1": _fake_lung(root / "lungs", "L1"), "L2": _fake_lung(root / "lungs", "L2")}
    c = Cache(root / "cache", "g", GEN, lungs)
    for lung in ("L1", "L2"):
        c.write_run(lung, 0, _arrays(), {}, "w1")
    c.write_run("L2", 1, _arrays(), {}, "w1")
    orphan = c.run_path("L1", 1)
    np.savez(orphan, **_arrays())                            # the writer died before the index line
    c.refresh()
    assert next_task(c, ["L1", "L2"], [], 0, None, random.Random(0)) == ("L1", 1)   # the fewest runs: L1
    orphan.unlink()                                          # a writer: claim, run file, (index line), release
    writer = Cache(root / "cache", "g", GEN)
    assert writer.claim("L1", 1)
    np.savez(orphan, **_arrays())                            # between its run file and its index line
    assert not c.claim("L1", 1) and orphan.is_file()         # claimed: not touched
    writer.release("L1", 1)                                  # ... and killed (released, no index line)
    assert c.claim("L1", 1) and not orphan.exists()          # ours now: the orphan is gone, solved again
    c.write_run("L1", 1, _arrays(), {}, "w1")
    c.release("L1", 1)
    assert not c.claim("L1", 1) and c.run_path("L1", 1).is_file()   # indexed: never claimed again
    c2 = Cache(root / "cache", "g", GEN)                     # a process that has not read the line yet
    assert not c2.claim("L1", 1) and c2.run_path("L1", 1).is_file() and 1 in c2.done_seeds("L1")


def test_reuse_rules():
    root = _fresh("reuse")
    lungs = {"L1": _fake_lung(root / "lungs", "L1")}
    Cache(root / "cache", "g", GEN, lungs)
    Cache(root / "cache", "g", dict(GEN, _comment="comments do not count"), lungs)
    for bad, text in ((lambda: Cache(root / "cache", "g", dict(GEN, frames=3)), "other generation settings"),
                      (lambda: Cache(root / "cache", "g", GEN, {"L1": _fake_lung(root / "lungs2", "L1", "h2")}),
                       "changed")):
        try:
            bad()
            raise AssertionError("no error")
        except GenerationMismatch as e:
            assert text in str(e), e


def _refused(make, text):
    try:
        make()
        raise AssertionError("no error")
    except GenerationMismatch as e:
        assert text in str(e), e


def test_files_changed_after_prepare():
    """The hashes are the files', not the prepare report's: lung.json or problem.npz edited after prepare is
    refused (static.npz stale), also for a lung already in the generation; unchanged files are not read again."""
    import os
    root = _fresh("files")
    lung = _fake_lung(root / "lungs", "L1")
    Cache(root / "cache", "g", GEN, {"L1": lung})
    entry = json.loads((root / "cache" / "g" / "lungs.json").read_text())["L1"]
    assert set(entry["stat"]) == {"lung_json", "problem"}
    Cache(root / "cache", "g", GEN, {"L1": lung})                      # unchanged: accepted
    (lung / "lung.json").write_text(json.dumps(dict(lung="edited")))
    _refused(lambda: Cache(root / "cache", "g", GEN, {"L1": lung}), "changed after prepare")
    _refused(lambda: Cache(root / "cache", "g2", GEN, {"L1": lung}), "changed after prepare")   # a new lung too
    lung = _fake_lung(root / "lungs", "L1")                            # back as prepared
    problem = lung / "setup" / "problem.npz"
    problem.write_text("h2")                                           # same size, new content
    _refused(lambda: Cache(root / "cache", "g", GEN, {"L1": lung}), "changed after prepare")
    _fake_lung(root / "lungs", "L1", "h2")                             # prepared again from the new setup
    _refused(lambda: Cache(root / "cache", "g", GEN, {"L1": lung}), "since it entered")
    # a known stat is trusted: same size and mtime, the file is not read (its hash would differ)
    lung = _fake_lung(root / "lungs", "L1")
    Cache(root / "cache", "g", GEN, {"L1": lung})
    st = problem.stat()
    problem.write_text("hX")
    os.utime(problem, ns=(st.st_atime_ns, st.st_mtime_ns))
    Cache(root / "cache", "g", GEN, {"L1": lung})


def test_sampling_order():
    """Two weight tables equal as dicts but ordered differently draw differently: refused; other keys reordered
    and comments do not count."""
    from eurelaps_gnn.config import GenerateConfig, build
    from eurelaps_gnn.generate import sampling
    root = _fresh("order")
    a = dict(GEN, sampling=dict(collapse={"supine": 0.5, "lateral_up": 0.3, "cone": 0.2}, nu=0.3))
    b = dict(GEN, sampling=dict(collapse={"lateral_up": 0.3, "supine": 0.5, "cone": 0.2}, nu=0.3))
    draws = [[sampling.draw(build(GenerateConfig, g, "generate").sampling, 0, "L1", "left", s).position
              for s in range(16)] for g in (a, b)]
    assert draws[0] != draws[1]                                         # why the order counts
    Cache(root / "cache", "g", a)
    _refused(lambda: Cache(root / "cache", "g", b), "order of sampling")
    Cache(root / "cache", "g", dict(seed=0, max_solve_s=10, frames=2, _c="x",
                                    sampling=dict(nu=0.3, collapse=dict(a["sampling"]["collapse"]))))


def test_fem_commit_warned():
    """Another eurelaps_lung commit (same version and rules) is a warning, not an error."""
    import logging
    root = _fresh("commit")
    c = Cache(root / "cache", "g", GEN)
    gfile = c.dir / "generation.json"
    g = json.loads(gfile.read_text())
    g["versions"]["eurelaps_lung_git"] = "0000000"
    gfile.write_text(json.dumps(g))
    seen = []
    h = logging.Handler()
    h.emit = lambda r: seen.append(r.getMessage())
    logging.getLogger("eurelaps_gnn.data.cache").addHandler(h)
    try:
        Cache(root / "cache", "g", GEN)
    finally:
        logging.getLogger("eurelaps_gnn.data.cache").removeHandler(h)
    assert any("at commit 0000000" in m for m in seen), seen


def test_dead_claim():
    """A seed claimed by a worker that died (the last free seed of the target): next_task gives it again and
    claim() takes it over at once (owner gone on this host); another host's claim waits for stale_s."""
    import random
    import socket
    import subprocess
    import sys
    import time
    from eurelaps_gnn.generate.worker import next_task
    root = _fresh("dead_claim")
    c = Cache(root / "cache", "g", GEN, {"L1": _fake_lung(root / "lungs", "L1")})
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()                                                 # a worker that died (reaped)
    claim = c.dir / "claims" / "L1" / "0"
    claim.parent.mkdir(parents=True)
    claim.write_text("%s %d %.0f" % (socket.gethostname(), p.pid, time.time()))
    assert c.claimed("L1") == set()
    assert next_task(c, ["L1"], [], 0, 1, random.Random(0), 3600) == ("L1", 0)      # was None: work left
    assert c.claim("L1", 0, stale_s=3600)
    c.release("L1", 0)
    claim.write_text("otherhost %d %.0f" % (os.getpid(), time.time()))             # alive for all we know
    assert c.claimed("L1", 3600) == {0} and next_task(c, ["L1"], [], 0, 1, random.Random(0), 3600) is None
    assert not c.claim("L1", 0, stale_s=3600)
    os.utime(claim, (time.time() - 7200, time.time() - 7200))
    assert next_task(c, ["L1"], [], 0, 1, random.Random(0), 3600) == ("L1", 0) and c.claim("L1", 0, stale_s=3600)


def test_shortfall():
    from eurelaps_gnn.config import PoolConfig
    from eurelaps_gnn.generate import shortfall
    root = _fresh("shortfall")
    lungs = {k: _fake_lung(root / "lungs", k) for k in ("L1", "L2")}
    c = Cache(root / "cache", "g", GEN, lungs)
    for seed in range(2):
        c.write_run("L1", seed, _arrays(), {}, "w")
    c.refresh()
    pool = PoolConfig(target_runs_per_lung=2, val_runs_per_lung=3)
    assert shortfall(c, lungs, [], pool) == {"L2": (0, 2)}
    assert shortfall(c, lungs, ["L1"], pool) == {"L1": (2, 3), "L2": (0, 2)}


def _writer(args):
    root, worker, n = args
    c = Cache(root, "g", GEN)
    got = []
    for seed in range(n):
        if c.claim("L1", seed):
            c.write_run("L1", seed, _arrays(), {}, worker)
            got.append(seed)
            c.release("L1", seed)
    return got


def test_two_writers():
    root = _fresh("writers")
    Cache(root / "cache", "g", GEN, {"L1": _fake_lung(root / "lungs", "L1")})
    with mp.get_context("spawn").Pool(2) as p:
        a, b = p.map(_writer, [(root / "cache", "w1", 40), (root / "cache", "w2", 40)])
    assert not set(a) & set(b) and sorted(a + b) == list(range(40)), (a, b)
    c = Cache(root / "cache", "g", GEN)
    assert sorted(e.seed for e in c.runs("L1")) == list(range(40))
    assert not list((c.dir / "runs" / "L1").glob("*.tmp*"))
    return "40 seeds, %d + %d, no duplicate" % (len(a), len(b))


def test_split_by_patient():
    meta = {}
    for i in range(20):
        ds = "A" if i < 14 else "B"
        for side in ("left", "right"):
            meta["%s_p%d_%s" % (ds, i, side)] = dict(patient_id="%s/p%d" % (ds, i), dataset=ds, side=side)
    train, val, rec = split_lungs(meta, SplitConfig(val_fraction=0.25))
    pv = {meta[l]["patient_id"] for l in val}
    pt = {meta[l]["patient_id"] for l in train}
    assert not pv & pt and len(pv) == 5 and len(train) + len(val) == 40, (len(pv), len(pt))
    assert {meta[l]["dataset"] for l in val} == {"A", "B"}             # stratified
    assert split_lungs(meta, SplitConfig(val_fraction=0.25))[1] == val    # deterministic
    _, val2, _ = split_lungs(meta, SplitConfig(hold_out_dataset="B"))
    assert {meta[l]["dataset"] for l in val2} == {"B"} and len(val2) == 12
    # learning curve: nested prefixes of a fixed order, same validation, the datasets' proportions kept
    subsets = {}
    for k in (3, 6, 10, 15):
        tr, va, r = split_lungs(meta, SplitConfig(val_fraction=0.25, train_patients=k))
        assert va == val and len(tr) == 2 * k and set(tr) <= set(train), k
        assert sum(v == "unused" for v in r["patients"].values()) == 15 - k
        subsets[k] = {meta[l]["patient_id"] for l in tr}
    assert subsets[3] < subsets[6] < subsets[10] < subsets[15] == pt
    n_b = sum(p.startswith("B/") for p in subsets[6])
    assert n_b == round(6 * sum(p.startswith("B/") for p in pt) / len(pt)), subsets[6]
    try:
        split_lungs(meta, SplitConfig(val_fraction=0.25, train_patients=16))
        raise AssertionError("more training patients than there are was accepted")
    except ValueError:
        pass
    return "5 of 20 patients (both lungs each) in validation; nested training subsets 3 < 6 < 10 < 15"


def test_sampler():
    root = _fresh("sampler")
    lungs = {k: _fake_lung(root / "lungs", k) for k in ("L1", "L2")}
    c = Cache(root / "cache", "g", GEN, lungs)
    for seed in range(50):                                   # L1 has 50 runs, L2 has 2: still 50 / 50
        c.write_run("L1", seed, _arrays(), {}, "w")
    for seed in range(2):
        c.write_run("L2", seed, _arrays(), {}, "w")
    c.refresh()
    s = LungBalancedSampler(c, ["L1", "L2"], 500, 4, SamplerConfig(recent_fraction=0.7, recent_runs=10), seed=1)
    items = list(s)
    assert len(items) == 2000 and all(it[0] == "run" and it[1].endswith(".npz") for it in items)
    n1 = sum("/L1/" in it[1] for it in items)
    assert 900 < n1 < 1100, n1
    recent = sum(int(it[1][-10:-4]) >= 40 for it in items if "/L1/" in it[1])
    assert 0.68 < recent / n1 < 0.84, recent / n1                       # 0.7 + 0.3 x 10/50
    s.set_epoch(3)
    a = list(s)
    s.set_epoch(3)
    assert a == list(s)                                       # deterministic per epoch
    v = validation_items(c, ["L2"], 1)
    assert v == [("run", e.path, k, False) for e in c.runs("L2")[:1] for k in range(2)]
    return "L1 %d / 2000 draws, recent %.2f" % (n1, recent / n1)


if __name__ == "__main__":
    helpers.run(globals())
