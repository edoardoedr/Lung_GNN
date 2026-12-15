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


def test_unknown_keys():
    _raises(lambda: build(TrainConfig, {"data": {"sorce": "online"}}, ""), "unknown key(s) in 'data'")
    _raises(lambda: build(TrainConfig, {"data": {"source": "x"}}, ""), "online | cache | loads")
    _raises(lambda: build(SamplingConfig, {"turn": {"inflated": 0.5}}, "s"), "sum 1")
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


if __name__ == "__main__":
    helpers.run(globals())
