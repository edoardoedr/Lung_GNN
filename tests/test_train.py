"""The training end to end on the two test lungs (M2b): source cache (data + physics loss, validation, resume),
online (the pool starts, finds the target reached, stops), loads (physics only); metrics.csv, checkpoints,
split.json, data_seen.jsonl."""

import csv
import json
import shutil

import helpers
from helpers import TMP

from eurelaps_gnn import training
from eurelaps_gnn.config import TrainConfig, load


def _cfg(name, balance=None, **data):
    cache, lungs = helpers.cache_with_runs()
    gfile = TMP / "generate_test.json"
    gfile.write_text(json.dumps(helpers.GEN))
    d = dict(source="cache", lungs=[str(lungs["test_a"]), str(lungs["test_b"])],
             split=dict(val_fraction=0.5, stratify=[]),
             cache=dict(dir=str(helpers.CACHE), generation=helpers.GEN_NAME),
             generate=dict(config=str(gfile), workers=1, val_runs_per_lung=2, target_runs_per_lung=helpers.N_RUNS,
                           threads=2),
             warmup=dict(runs_per_lung=2, timeout_s=600), steps_per_epoch=3, batch_graphs=2, loader_workers=0,
             normaliser_frames=8)
    d.update(data)
    raw = dict(output_dir=str(TMP / "runs"), run_name=name, device="cpu", dtype="float32", data=d,
               model=dict(type="mgn_torch", params=dict(hidden=16, blocks=2)),
               loss=dict(terms=[dict(type="data_mse", weight=1.0),
                                dict(type="physics_residual", weight=dict(schedule="linear", **{"from": 0.0},
                                                                          to=0.1, epochs=[0, 1]))],
                         **(dict(balance=balance) if balance else {})),
               optim=dict(epochs=2, lr=1e-3, lr_final=1e-4),
               validate=dict(metrics=["nodal_error", "collapse_percent_error", "admissibility", "physics_residual"]))
    cfg, raw, _ = load(TrainConfig, raw, base_dir=TMP)
    shutil.rmtree(cfg.run_dir, ignore_errors=True)
    cfg.run_dir.mkdir(parents=True)
    (cfg.run_dir / "config_used_train.json").write_text(json.dumps(dict(raw, _base_dir=str(TMP))))  # as main_train
    return cfg


def _rows(cfg):
    with open(cfg.run_dir / "metrics.csv") as f:
        return list(csv.DictReader(f))


def test_run_name_used_is_refused():
    """main_train.py refuses a run folder that holds a run (checkpoints, metrics.csv) unless --resume."""
    from eurelaps_gnn.runner import check_new_run
    d = TMP / "used_run"
    shutil.rmtree(d, ignore_errors=True)
    check_new_run(d, False)                                     # new folder: fine
    d.mkdir(parents=True)
    (d / "metrics.csv").write_text("epoch\n")
    try:
        check_new_run(d, False)
        raise AssertionError("a used run folder was accepted")
    except SystemExit as e:
        assert "--resume" in str(e) and "run_name" in str(e), e
    check_new_run(d, True)                                      # --resume: fine
    shutil.rmtree(d)


def test_cache_source_and_resume():
    helpers.need_case()
    cfg = _cfg("smoke_cache", balance={"type": "relobralo"}, loader_workers=2)
    training.run(cfg, cfg.run_dir)
    rows = _rows(cfg)
    assert [r["epoch"] for r in rows] == ["0", "1"], rows
    assert float(rows[1]["train/physics_residual"]) > 0 and float(rows[1]["val/nodal_error_mean"]) > 0
    assert "train/lambda/physics_residual" in rows[1] and "val/lambda/data_mse" not in rows[1]
    assert float(rows[1]["train/grad_norm"]) > 0
    import torch
    st = torch.load(cfg.run_dir / "checkpoints/last.pt", weights_only=False)
    assert st["loss_state"]["balancer"]["steps"] == 6 and "rng" in st
    assert "val/collapse_percent_error_abs_mean" in rows[1] and "val/admissibility_J_min_mean" in rows[1]
    for f in ("checkpoints/last.pt", "checkpoints/best.pt", "split.json", "data_seen.jsonl"):
        assert (cfg.run_dir / f).is_file(), f
    split = json.loads((cfg.run_dir / "split.json").read_text())
    assert len(split["train"]) == 1 and len(split["val"]) == 1
    cfg.optim.epochs = 3
    training.run(cfg, cfg.run_dir, resume=True)
    assert [r["epoch"] for r in _rows(cfg)] == ["0", "1", "2"]
    lungs = cfg.data.lungs                                       # a resume whose lungs would change the split
    cfg.data.lungs, cfg.optim.epochs = lungs[:1], 4
    try:
        training.run(cfg, cfg.run_dir, resume=True)
        raise AssertionError("resume with another split accepted")
    except ValueError as e:
        assert "split changed" in str(e), e
    cfg.data.lungs, cfg.optim.epochs = lungs, 3
    assert len(json.loads((cfg.run_dir / "split.json").read_text())["train"]) == 1   # not overwritten
    _eval_frames(cfg)
    _best_on_validated_epochs()
    return "val nodal error %.2f mm after 2 epochs" % float(rows[1]["val/nodal_error_mean"])


def _best_on_validated_epochs():
    """validate.every_epochs 2: best.pt is chosen among the validated epochs (1, 3) by the validation error,
    never by the training loss of the others."""
    import torch
    cfg = _cfg("smoke_every2")
    cfg.optim.epochs, cfg.validate.every_epochs = 4, 2
    training.run(cfg, cfg.run_dir)
    rows = _rows(cfg)
    val = {int(r["epoch"]): float(r["val/nodal_error_mean"]) for r in rows if r.get("val/nodal_error_mean")}
    assert sorted(val) == [1, 3], val
    st = torch.load(cfg.run_dir / "checkpoints/best.pt", weights_only=False)
    want = min(val, key=val.get)
    assert st["epoch"] == want and abs(st["best"] - val[want]) < 1e-9, (st["epoch"], st["best"], val)


def test_gino_trains_and_resumes():
    """GINO (complex weights) through the trainer: data + physics loss, checkpoint, resume, the best checkpoint in the
    prediction."""
    try:
        import neuralop  # noqa: F401
    except ImportError as e:
        return "not run (%s)" % type(e).__name__
    import torch

    from eurelaps_gnn.inference.surrogate import Surrogate
    cfg = _cfg("smoke_gino")
    cfg.model = dict(type="gino", params=dict(hidden=8, blocks=2, modes=[4, 4, 4], in_mlp=[16], out_mlp=[16]))
    training.run(cfg, cfg.run_dir)
    cfg.optim.epochs = 3
    training.run(cfg, cfg.run_dir, resume=True)
    rows = _rows(cfg)
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
    saved = torch.load(cfg.run_dir / "checkpoints" / "last.pt", weights_only=False)["model_state"]
    sur = Surrogate.load(cfg.run_dir, device="cpu", checkpoint="last")
    mine = sur.model.state_dict()
    assert any(v.is_complex() for v in saved.values()) and all(torch.equal(v, mine[k]) for k, v in saved.items())
    return "val nodal error %s mm" % rows[-1]["val/nodal_error_mean"]


def test_frozen_frame_set():
    """data.cache.freeze: the runs at the start are the training's to its end (frames.json), a resume and the
    evaluation of its split use them while the cache grows; frames_from: another training on exactly those; another
    generation, a run solved again, or other validation lungs are refused; scripts/freeze_frames.py recovers the set
    of a training that did not freeze it."""
    import importlib.util
    from eurelaps_gnn.data import build_data, manifest
    from eurelaps_gnn.data.cache import Cache
    from eurelaps_gnn.evaluation.split import split_frames
    cache, lungs = helpers.cache_with_runs()
    root = TMP / "cache_freeze"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(helpers.CACHE / helpers.GEN_NAME, root / helpers.GEN_NAME)
    where = dict(dir=str(root), generation=helpers.GEN_NAME)

    def solved(lung, seed, like=0):                            # another finished run, as a generator writes it
        c = Cache(root, helpers.GEN_NAME, check_versions=False)
        e = next(e for e in c.runs(lung) if e.seed == like)
        with open(c.dir / "index" / "later.jsonl", "a") as f:
            f.write(json.dumps(dict(lung_id=lung, seed=seed, status="ok", n_frames=e.n_frames, time=e.time + 1e6,
                                    path="runs/%s/%06d.npz" % (lung, seed), params=e.params)) + "\n")
        shutil.copy(e.path, c.run_path(lung, seed))

    old = _cfg("smoke_unfrozen", cache=dict(where))            # as every training so far
    training.run(old, old.run_dir)
    m0 = manifest.read(old.run_dir / "frames.json")
    assert m0["train"] is None and len(m0["val"]) == 1
    cfg = _cfg("smoke_frozen", cache=dict(where, freeze=True))
    training.run(cfg, cfg.run_dir)
    m = manifest.read(cfg.run_dir / "frames.json")
    (tl, truns), (vl, vruns) = *m["train"].items(), *m["val"].items()
    assert len(truns) == helpers.N_RUNS and [r[0] for r in sorted(vruns)] == [0, 1] and m["signature"]["val"]
    assert m["generation"] == helpers.GEN_NAME and m["val"] == m0["val"]

    # recovered from the unfrozen run before and after the cache grows: the same runs
    spec = importlib.util.spec_from_file_location("freeze_frames", helpers.ROOT / "scripts" / "freeze_frames.py")
    fz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fz)
    (old.run_dir / "frames.json").unlink()                     # a run from before frames.json
    before = split_frames(old, old.run_dir, "val")[3]
    solved(tl, 77)
    solved(vl, 78)
    out = TMP / "frames" / "recovered.json"
    shutil.rmtree(out.parent, ignore_errors=True)
    assert fz.main([str(old.run_dir), "--out", str(out)]) == 0
    r = manifest.read(out)
    assert (r["train"], r["val"], r["signature"]) == (m["train"], m["val"], m["signature"])
    try:
        fz.main([str(old.run_dir), "--out", str(out)])
        raise AssertionError("an existing frame set was overwritten")
    except SystemExit:
        pass

    # the resume and the offline evaluation keep the set
    cfg.optim.epochs = 3
    training.run(cfg, cfg.run_dir, resume=True)
    assert manifest.read(cfg.run_dir / "frames.json") == m
    rows = _rows(cfg)
    assert [x["cache_runs"] for x in rows] == [str(helpers.N_RUNS)] * 3 and {x["new_runs"] for x in rows} == {"0"}
    seeds = lambda its: {int(i[1].rsplit("/", 1)[1][:-4]) for i in its}
    assert seeds(split_frames(cfg, cfg.run_dir, "train")[3]) == set(range(helpers.N_RUNS))
    assert 77 in seeds(split_frames(old, old.run_dir, "train")[3])         # not frozen: the cache as it is now
    items = split_frames(cfg, cfg.run_dir, "val")[3]
    assert items == before == split_frames(old, old.run_dir, "val", frames=out)[3]
    assert manifest.signature(items) == m["signature"]["val"] and manifest.generation_of(items) == helpers.GEN_NAME

    # another training on that set
    new = _cfg("smoke_from", cache=dict(where, frames_from=str(out)))
    data = build_data(new, new.run_dir)
    assert seeds(data.train_sampler) <= set(range(helpers.N_RUNS)) and data.set_epoch(1) == 0
    assert data.val_loader.sampler.items == items
    assert manifest.read(new.run_dir / "frames.json")["signature"] == m["signature"]

    def refused(text, **kw):
        bad = TMP / "frames" / "bad.json"
        bad.write_text(json.dumps(dict(m, **kw)))
        c = _cfg("smoke_bad", cache=dict(where, frames_from=str(bad)))
        try:
            build_data(c, c.run_dir)
        except ValueError as e:
            assert text in str(e), e
            return
        raise AssertionError("accepted: %s" % text)
    refused("generation gen_x", generation="gen_x")
    refused("solved again", train={tl: [[s, n, t + 1.0] for s, n, t in truns]})
    refused("validation lungs", val={tl: vruns})
    refused("not frozen", train=None)
    return "train %d runs [%s], val %d frames [%s]" % (len(truns), m["signature"]["train"], len(items),
                                                       m["signature"]["val"])


def test_validation_frames():
    """validate.max_samples: the frames drawn are saved (val_frames); a resume with another max_samples, the offline
    evaluation and frames_from use exactly them; a frozen run's resume without its frames.json is refused, and so is
    a frozen resume of a run that was not frozen; a run solved again keeps the signature, not the fingerprint."""
    from dataclasses import replace
    from eurelaps_gnn.data import build_data, manifest
    from eurelaps_gnn.evaluation.split import split_frames
    helpers.cache_with_runs()
    root = TMP / "cache_valframes"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(helpers.CACHE / helpers.GEN_NAME, root / helpers.GEN_NAME)
    where = dict(dir=str(root), generation=helpers.GEN_NAME)

    def refused(text, cfg, state):
        try:
            build_data(cfg, cfg.run_dir, state)
        except manifest.ManifestMismatch as e:
            assert text in str(e), e
            return
        raise AssertionError("accepted: %s" % text)

    cfg = _cfg("smoke_valframes", cache=dict(where, freeze=True))
    cfg.validate.max_samples = 2
    data = build_data(cfg, cfg.run_dir)
    f = cfg.run_dir / "frames.json"
    m = manifest.read(f)
    chosen = data.val_loader.sampler.items
    every = manifest.items_of(manifest.entries(m, "val", data.cache))
    assert len(chosen) == 2 < len(every) and m["version"] == manifest.VERSION and len(m["val_frames"]) == 2
    assert m["signature"]["val"] == manifest.signature(chosen) != manifest.signature(every)
    state = data.normaliser.state_dict()

    cfg.validate.max_samples = 3                                 # resume with another value: the saved frames
    assert build_data(cfg, cfg.run_dir, state).val_loader.sampler.items == chosen
    assert manifest.read(f) == m
    assert split_frames(cfg, cfg.run_dir, "val")[3] == chosen    # offline evaluation
    new = _cfg("smoke_valframes_from", cache=dict(where, frames_from=str(f)))
    assert build_data(new, new.run_dir).val_loader.sampler.items == chosen
    assert manifest.read(new.run_dir / "frames.json")["val_frames"] == m["val_frames"]
    v1 = {k: v for k, v in m.items() if k not in ("val_frames", "fingerprint")}
    f.write_text(json.dumps(dict(v1, version=1)))               # a run of 2026-12-21: drawn again as it did
    cfg.validate.max_samples = 2
    assert split_frames(cfg, cfg.run_dir, "val")[3] == chosen
    assert build_data(cfg, cfg.run_dir, state).val_loader.sampler.items == chosen
    manifest.write(m, f)

    f.rename(f.with_suffix(".bak"))                              # the frozen set lost: no rebuild from the cache
    refused("restore the file", cfg, state)
    unfrozen = _cfg("smoke_valframes_unfrozen", cache=dict(where))
    st = build_data(unfrozen, unfrozen.run_dir).normaliser.state_dict()
    unfrozen.data.cache.freeze = True
    refused("not frozen", unfrozen, st)

    runs = manifest.entries(m, "val", data.cache)                # the same runs solved again: other times
    again = {l: [replace(e, time=e.time + 1.0) for e in es] for l, es in runs.items()}
    assert manifest.fingerprint(chosen, runs) == m["fingerprint"]["val"] == manifest.fingerprint(chosen, data.cache)
    assert manifest.fingerprint(chosen, again) != m["fingerprint"]["val"]
    return "val %d of %d frames [%s, %s]" % (len(chosen), len(every), m["signature"]["val"], m["fingerprint"]["val"])


def _eval_frames(cfg):
    """scripts/eval_frames.py on the run: a row per validation frame; its mean error is the training's."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_frames", helpers.ROOT / "scripts" / "eval_frames.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    assert ev.main([str(cfg.run_dir), "--checkpoint", "last", "--top", "3"]) == 0
    with open(cfg.run_dir / "eval" / "frames_val_last.csv") as f:
        frames = list(csv.DictReader(f))
    last = _rows(cfg)[-1]
    assert 0 < len(frames) <= 2 * helpers.GEN["frames"], len(frames)  # 2 validation runs of the val lung
    assert {r["lung_id"] for r in frames} == set(json.loads((cfg.run_dir / "split.json").read_text())["val"])
    mean = sum(float(r["err_mean"]) for r in frames) / len(frames)
    assert abs(mean - float(last["val/nodal_error_mean"])) < 1e-3 * max(1.0, mean), (mean, last)
    assert "collapse_percent_error_abs" in frames[0] and frames[0]["position"]


def test_online_source():
    helpers.need_case()
    cfg = _cfg("smoke_online", source="online")
    training.run(cfg, cfg.run_dir)
    logs = list((cfg.run_dir / "logs").glob("generator_*.log"))
    assert logs and "nothing left to solve" in logs[0].read_text()
    return "pool started and stopped (target reached)"


def test_loads_source():
    helpers.need_case()
    cfg = _cfg("smoke_loads", source="loads", curriculum={"lam": {"from": 0.2, "to": 1.0, "epochs": [0, 1]}})
    cfg.loss = dict(terms=[dict(type="physics_residual", weight=1.0), dict(type="admissibility", weight=0.1)])
    training.run(cfg, cfg.run_dir)
    rows = _rows(cfg)
    assert "train/physics_residual" in rows[-1] and "val/nodal_error_mean" in rows[-1]
    return "physics only: residual %s mm, skipped graphs %s" % (rows[-1].get("train/physics_residual/residual_mm"),
                                                               rows[-1].get("train/physics_residual/skipped_graphs"))


if __name__ == "__main__":
    helpers.run(globals())
