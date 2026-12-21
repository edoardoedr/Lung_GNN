"""config.py: extends, overrides (list indices), unknown keys, the stage dataclasses, the shipped configs."""

import json

import helpers
from helpers import ROOT, TMP

from eurelaps_gnn.config import (DatasetConfig, EvaluateConfig, GenerateConfig, SamplingConfig, TrainConfig,
                                 apply_overrides, build, load, read_json)


def _raises(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
        return
    raise AssertionError("no error (expected %r)" % text)


def test_extends_and_overrides():
    d = TMP / "cfg"
    d.mkdir(parents=True, exist_ok=True)
    (d / "base.json").write_text(json.dumps({"a": {"x": 1, "y": [1, 2]}, "loss": {"terms": [{"w": 1}, {"w": 2}]}}))
    (d / "child.json").write_text(json.dumps({"extends": "base.json", "a": {"y": [3]}, "b": 2}))
    raw = read_json(d / "child.json")
    assert raw == {"a": {"x": 1, "y": [3]}, "loss": {"terms": [{"w": 1}, {"w": 2}]}, "b": 2}, raw
    apply_overrides(raw, ["loss.terms.1.w=0.3", "a.z={\"k\": 1}", "c.d=text", "loss.terms.-1.v=1"])
    assert raw["loss"]["terms"][1] == {"w": 0.3, "v": 1} and raw["a"]["z"] == {"k": 1} and raw["c"]["d"] == "text"
    _raises(lambda: apply_overrides(raw, ["loss.terms.5.w=1"]), "out of a list")
    _raises(lambda: apply_overrides(raw, ["b.x=1"]), "not a section")


def test_model_replaced_by_extends():
    """A child config with another model.type replaces the parent's model; the same type (or none) merges into it;
    --set still reaches single parameters."""
    d = TMP / "cfg"
    d.mkdir(parents=True, exist_ok=True)
    mgn = {"type": "mgn_physicsnemo", "params": {"hidden": 128, "blocks": 15, "aggregation": "sum"}}
    (d / "m0.json").write_text(json.dumps({"model": mgn, "data": {"batch_graphs": 4}}))
    (d / "m1.json").write_text(json.dumps({"extends": "m0.json", "run_name": "m1"}))
    for child, want in (
            ({"type": "transolver", "params": {"slices": 16}}, {"type": "transolver", "params": {"slices": 16}}),
            ({"type": "transolver"}, {"type": "transolver"}),
            ({"type": "mgn_physicsnemo", "params": {"blocks": 9}}, dict(mgn, params=dict(mgn["params"], blocks=9))),
            ({"params": {"blocks": 9}}, dict(mgn, params=dict(mgn["params"], blocks=9)))):
        (d / "m2.json").write_text(json.dumps({"extends": "m1.json", "model": child}))     # through two levels
        raw = read_json(d / "m2.json")
        assert raw["model"] == want and raw["data"] == {"batch_graphs": 4}, raw
    from eurelaps_gnn.registry import MODELS
    cfg, _, _ = load(TrainConfig, ROOT / "configs/train/exp_no_transolver_fast.json", ["model.params.slices=64"])
    p = MODELS.params(cfg.model)[1]
    assert cfg.model["type"] == "transolver" and p.slices == 64 and p.hidden == 128
    base, _, _ = load(TrainConfig, ROOT / "configs/train/exp1_luna16.json")
    assert (cfg.loss, cfg.optim, cfg.data.split, cfg.data.exclude, cfg.data.lungs, cfg.data.augment, cfg.features) == (
        base.loss, base.optim, base.data.split, base.data.exclude, base.data.lungs, base.data.augment, base.features)


def test_unknown_keys():
    _raises(lambda: build(TrainConfig, {"data": {"sorce": "online"}}, ""), "unknown key(s) in 'data'")
    _raises(lambda: build(TrainConfig, {"data": {"source": "x"}}, ""), "online | cache | loads")
    _raises(lambda: build(SamplingConfig, {"turn": {"inflated": 0.5}}, "s"), "sum 1")
    _raises(lambda: build(TrainConfig, {"data": {"source": "online", "cache": {"freeze": True}}}, ""), "only with")
    _raises(lambda: build(TrainConfig, {"data": {"source": "cache", "cache": {"frames_from": "f", "until": 1.0}}}, ""),
            "decides the runs")
    _raises(lambda: build(EvaluateConfig, {"frames": "f.json"}, ""), "against split")
    t = build(TrainConfig, {"_c": 1, "data": {"_c": 2, "split": {"val_fraction": 0.2}}}, "")
    assert t.data.split.val_fraction == 0.2 and t.data.sampler.recent_fraction == 0.7


def test_shipped_configs():
    """Every JSON in configs/ loads with its stage dataclass (after extends)."""
    n = 0
    for f in sorted((ROOT / "configs").rglob("*.json")):
        rel = f.relative_to(ROOT / "configs").parts
        cls = dict(datasets=DatasetConfig, train=TrainConfig, evaluate=EvaluateConfig).get(rel[0], GenerateConfig)
        cfg, raw, base = load(cls, f)
        if cls is EvaluateConfig:
            build(GenerateConfig, read_json(cfg.path(cfg.generate)), "generate")
        if cls is TrainConfig:
            from eurelaps_gnn.registry import LOSSES, MODELS
            MODELS.params(cfg.model)
            for t in cfg.loss["terms"]:
                LOSSES.params(t)
            g = read_json(cfg.path(cfg.data.generate.config))
            build(GenerateConfig, g, "generate")
        n += 1
    assert n >= 5, n
    return "%d configs" % n



def test_optimiser():
    """optim.type: built-in names and "module:Class" with optim.params."""
    import torch
    from eurelaps_gnn.config import OptimConfig
    from eurelaps_gnn.training import optim
    m = torch.nn.Linear(2, 2)
    opt, sched = optim.build(m, OptimConfig(type="torch.optim:SGD", lr=0.1, lr_final=0.01, epochs=3,
                                            params=dict(momentum=0.9)))
    assert isinstance(opt, torch.optim.SGD) and opt.param_groups[0]["momentum"] == 0.9
    sched.step(), sched.step()
    assert abs(opt.param_groups[0]["lr"] - 0.01) < 1e-12
    opt, _ = optim.build(m, OptimConfig(type="adamw", weight_decay=0.01, params=dict(betas=[0.9, 0.99])))
    assert isinstance(opt, torch.optim.AdamW) and opt.param_groups[0]["weight_decay"] == 0.01
    try:
        optim.build(m, OptimConfig(type="lion"))
        raise AssertionError("unknown optimiser accepted")
    except ValueError:
        pass


def test_split_val_from():
    """split.val_from: the earlier split's validation lungs exactly, the new dataset's patients all train; a missing
    validation patient or lung is an error; not with hold_out_dataset."""
    from eurelaps_gnn.config import SplitConfig
    from eurelaps_gnn.data.splits import split_lungs

    def lungs(ds, n):
        return {"%s_p%02d_%s" % (ds, i, s): dict(patient_id="%s_p%02d" % (ds, i), dataset=ds, side=s)
                for i in range(n) for s in ("left", "right")}

    idc = lungs("idc", 20)
    _, val0, rec0 = split_lungs(idc, SplitConfig(val_fraction=0.2))
    assert len(val0) == 8
    both = dict(idc, **lungs("luna16", 40))
    train, val, rec = split_lungs(both, SplitConfig(val_fraction=0.2, val_from="old/split.json"), rec0)
    assert val == val0 and rec["val_from"] == "old/split.json"
    assert len(train) == len(both) - len(val0) and sum(t.startswith("luna16") for t in train) == 80
    # without val_from the new patients move the validation set (what val_from is for)
    assert split_lungs(both, SplitConfig(val_fraction=0.2))[1] != val0
    # learning curve on top: nested prefixes, same validation
    t10 = split_lungs(both, SplitConfig(val_fraction=0.2, val_from="x", train_patients=10), rec0)
    assert t10[1] == val0 and set(t10[0]) <= set(train) and len(t10[0]) == 20
    for drop in (val0[:2], val0[:1]):                       # a whole validation patient, or one of its lungs
        try:
            split_lungs({k: v for k, v in both.items() if k not in drop}, SplitConfig(val_from="x"), rec0)
            raise AssertionError("missing validation lungs accepted")
        except ValueError:
            pass
    # variants (DatasetConfig.variant): the same patients' lungs with a suffix keep the earlier validation set
    var = {"%s_%s" % (k, v): m for k, m in both.items() for v in ("g4", "g6", "g8")}
    tv, vv, _ = split_lungs(var, SplitConfig(val_from="x"), rec0)
    assert vv == sorted("%s_%s" % (k, v) for k in val0 for v in ("g4", "g6", "g8")) and len(tv) == 3 * len(train)
    try:
        split_lungs({k: m for k, m in var.items() if not k.startswith(val0[0] + "_")}, SplitConfig(val_from="x"), rec0)
        raise AssertionError("a validation lung without any variant accepted")
    except ValueError:
        pass
    try:
        SplitConfig(val_from="x", hold_out_dataset="idc")
        raise AssertionError("val_from with hold_out_dataset accepted")
    except ValueError:
        pass
    return "val %d lungs kept, %d train" % (len(val), len(train))


if __name__ == "__main__":
    helpers.run(globals())
