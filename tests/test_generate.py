"""generate/: the draws (deterministic, in range, lateral up by side), a reused solver gives the same run as a
fresh one (M2), the worker pool as real processes on one cache (no seed solved twice, validation seeds first,
the target reached), --show."""

import json
import shutil

import numpy as np

import helpers
from helpers import TMP

from eurelaps_gnn.config import GenerateConfig, PoolConfig, SamplingConfig, build
from eurelaps_gnn.generate import sampling


def test_draws():
    s = SamplingConfig()
    ds = [sampling.draw(s, 0, "L", "left", k) for k in range(256)]
    assert ds[17] == sampling.draw(s, 0, "L", "left", 17)
    assert ds[17] != sampling.draw(s, 0, "M", "left", 17)               # another lung: another sequence
    E = np.array([d.E_Pa for d in ds])
    assert E.min() >= 160 and E.max() <= 16000 and abs(np.log10(E).mean() - np.log10(1600)) < 0.05
    for d in ds:
        assert abs(np.linalg.norm(d.e_col) - 1) < 1e-12 and d.turn in ("inflated", "collapsing")
        if d.position == "lateral_up":
            assert d.e_col == (-1.0, 0.0, 0.0)                           # left lung up: lying on the right side
    frac = {p: np.mean([d.position == p for d in ds]) for p in s.collapse}
    assert all(abs(frac[p] - w) < 0.02 for p, w in s.collapse.items()), frac   # Sobol: even coverage
    assert sampling.draw(s, 0, "L", "right", 3).e_col != sampling.draw(s, 0, "L", "left", 3).e_col or \
        ds[3].position in ("supine", "prone")
    return "positions %s" % {k: round(v, 3) for k, v in frac.items()}


def test_reuse_equals_fresh():
    from eurelaps_gnn.generate.worker import Generator
    lungs = helpers.prepared_lungs()
    gen = build(GenerateConfig, dict(helpers.GEN), "g")
    g = Generator(gen, lungs)
    g.run("test_a", 5)                                                  # leaves the solver in another state
    a, _ = g.run("test_a", 6)
    b, _ = Generator(gen, lungs).run("test_a", 6)
    assert str(a["status"]) == str(b["status"]) == "ok"
    d = float(np.abs(a["U"] - b["U"]).max())
    assert d <= 1e-5, d                                                 # U is stored in float32
    return "max |U reused - U fresh| = %.1e mm" % d


def test_pool_processes():
    from eurelaps_gnn import generate
    lungs = helpers.prepared_lungs()
    root = TMP / "pool_cache"
    shutil.rmtree(root, ignore_errors=True)
    raw = dict(frames=2, max_solve_s=120, seed=3)
    pool = PoolConfig(workers=2, val_runs_per_lung=2, target_runs_per_lung=2, threads=2)
    counts = generate.run(build(GenerateConfig, raw, "g"), raw, [str(lungs["test_a"]), str(lungs["test_b"])], root, "g", pool,
                          val=["test_b"], log_dir=root / "logs")
    assert set(counts) == {"test_a", "test_b"}, counts
    from eurelaps_gnn.data.cache import Cache
    c = Cache(root, "g")
    seeds = {l: sorted(c.done_seeds(l)) for l in lungs}
    assert seeds["test_b"][:2] == [0, 1] and seeds["test_a"] == [0, 1], seeds
    lines = [json.loads(x) for f in (c.dir / "index").glob("*.jsonl") for x in f.read_text().splitlines()]
    keys = [(x["lung_id"], x["seed"]) for x in lines]
    assert len(keys) == len(set(keys)) == 4, keys                       # no seed solved twice
    assert len({x for x in (c.dir / "index").glob("*.jsonl")}) == 2      # both workers did work
    assert not list((c.dir / "claims").rglob("*[0-9]"))                 # no claim left
    return "4 runs by 2 processes, %s" % ", ".join("%s %s" % (k, v) for k, v in counts.items())


def test_show():
    from eurelaps_gnn import generate
    lungs = helpers.prepared_lungs()
    d, cmd = generate.show(build(GenerateConfig, dict(helpers.GEN), "g"), lungs["test_a"], 2)
    assert d == sampling.draw(SamplingConfig(), 0, "test_a", "right", 2)
    assert "main_predict.py --config" in cmd and "physics.E_Pa=%r" % d.E_Pa in cmd
    return cmd[:90] + "..."


if __name__ == "__main__":
    helpers.run(globals())
