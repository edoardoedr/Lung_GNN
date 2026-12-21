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



def test_rebase_generation():
    """scripts/rebase_generation.py: a generation drawn with 20 % "collapsing" moved to {"inflated": 1.0} keeps
    the inflated runs (their draw is unchanged), drops the others; the Cache then opens with the new settings
    and the generator would solve the dropped seeds again."""
    import importlib.util
    from eurelaps_gnn.data.cache import Cache
    spec = importlib.util.spec_from_file_location("rebase", helpers.ROOT / "scripts" / "rebase_generation.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    root = TMP / "rebase"
    shutil.rmtree(root, ignore_errors=True)
    lung = root / "lungs" / "L"
    lung.mkdir(parents=True)
    (lung / "prepare_report.json").write_text(json.dumps(dict(side="left", hashes={})))
    old = dict(frames=2, seed=0, sampling=dict(turn={"inflated": 0.8, "collapsing": 0.2}))
    new = dict(frames=2, seed=0, sampling=dict(turn={"inflated": 1.0}))
    c = Cache(root / "cache", "g", old)
    (c.dir / "lungs.json").write_text(json.dumps({"L": dict(folder=str(lung), hashes={})}))
    s_old = build(GenerateConfig, old, "generate").sampling
    turns = {}
    for seed in range(40):
        d = sampling.draw(s_old, 0, "L", "left", seed)
        turns[seed] = d.turn
        arrays = dict(status=np.array("ok"), lam=np.array([0.5, 1.0]))
        c.write_run("L", seed, arrays, dict(d.to_dict(), overrides=sampling.overrides(d)), "w%d" % (seed % 2))
    n_col = sum(t == "collapsing" for t in turns.values())
    assert 0 < n_col < 40
    cfg = root / "new.json"
    cfg.write_text(json.dumps(new))
    assert rb.main([str(c.dir), "--config", str(cfg)]) == 0                   # report only: nothing changes
    assert len(Cache(root / "cache", "g", old).done_seeds("L")) == 40
    (c.dir / "claims" / "L").mkdir(parents=True, exist_ok=True)
    (c.dir / "claims" / "L" / "3").write_text("x")
    try:
        rb.main([str(c.dir), "--config", str(cfg), "--apply"])
        raise AssertionError("a running generator was not refused")
    except SystemExit as e:
        assert "stop the generator" in str(e)
    (c.dir / "claims" / "L" / "3").unlink()
    bad = root / "bad.json"
    bad.write_text(json.dumps(dict(new, frames=3)))
    try:
        rb.main([str(c.dir), "--config", str(bad), "--apply"])
        raise AssertionError("a change outside sampling was accepted")
    except SystemExit as e:
        assert "frames" in str(e)
    assert rb.main([str(c.dir), "--config", str(cfg), "--apply"]) == 0
    c2 = Cache(root / "cache", "g", new)                                       # the new settings: no mismatch
    kept = c2.done_seeds("L")
    assert kept == {k for k, t in turns.items() if t == "inflated"}, kept
    assert all(c2.run_path("L", k).is_file() == (k in kept) for k in range(40))
    assert len(list((c2.dir / "_dropped").rglob("*.npz"))) == n_col
    g = json.loads((c2.dir / "generation.json").read_text())
    assert g["rebased"][0]["dropped"] == n_col and g["rebased"][0]["previous"] == old
    try:
        Cache(root / "cache", "g", old)
        raise AssertionError("the old settings still open the generation")
    except ValueError:
        pass
    shutil.rmtree(root)
    return "%d of 40 runs collapsing, dropped" % n_col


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


def test_workers_failing_is_an_error():
    """Workers that exit without reaching the target: generate.run raises Incomplete, main_generate exits 1."""
    from eurelaps_gnn import generate
    lungs = helpers.prepared_lungs()
    root = TMP / "pool_fail"
    shutil.rmtree(root, ignore_errors=True)
    raw = dict(frames=2, max_solve_s=120, seed=3)
    pool = PoolConfig(workers=2, target_runs_per_lung=2, threads=1, python="/usr/bin/false")
    try:
        generate.run(build(GenerateConfig, raw, "g"), raw, [str(lungs["test_a"])], root, "g", pool,
                     log_dir=root / "logs")
        raise AssertionError("no error")
    except generate.Incomplete as e:
        assert "2 of 2 workers" in str(e) and "below the target" in str(e) and not e.interrupted, e
        return str(e)[:100]


def test_exclude_from_train_config():
    """main_generate.py --exclude-from: the train config's data.exclude (and --exclude) reach the generator, which
    leaves those lungs out."""
    import sys
    from unittest import mock
    sys.path.insert(0, str(helpers.ROOT))
    import main_generate
    from eurelaps_gnn import generate
    from eurelaps_gnn.data.static import find_lungs
    train = TMP / "exclude_train.json"
    train.write_text(json.dumps({"extends": str(helpers.ROOT / "configs/train/base.json"),
                                 "data": {"exclude": ["test_b"]}}))
    seen = {}
    with mock.patch.object(generate, "run", lambda *a, **k: seen.update(exclude=k.get("exclude", a[9] if len(a) > 9 else None))):
        main_generate.main(["--config", str(helpers.ROOT / "configs/generate.json"), "--lungs", str(TMP / "lungs/*"),
                            "--cache", str(TMP / "exclude_cache"), "--generation", "g", "--exclude-from", str(train),
                            "--exclude", "test_c"])
    assert seen["exclude"] == ["test_c", "test_b"], seen
    helpers.prepared_lungs()
    assert list(find_lungs([str(TMP / "lungs/*")], exclude=seen["exclude"])) == ["test_a"]
    shutil.rmtree(TMP / "exclude_cache", ignore_errors=True)


def test_show():
    from eurelaps_gnn import generate
    lungs = helpers.prepared_lungs()
    d, cmd = generate.show(build(GenerateConfig, dict(helpers.GEN), "g"), lungs["test_a"], 2)
    assert d == sampling.draw(SamplingConfig(), 0, "test_a", "right", 2)
    assert "main_predict.py --config" in cmd and "physics.E_Pa=%r" % d.E_Pa in cmd
    return cmd[:90] + "..."


if __name__ == "__main__":
    helpers.run(globals())
