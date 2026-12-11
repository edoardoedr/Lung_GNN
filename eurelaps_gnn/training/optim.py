"""Optimiser and learning-rate schedule (MeshGraphNets: Adam, exponential decay to lr_final over the epochs).

optim.type: "adam" | "adamw" | "module:Class" (any torch-style optimiser, e.g. one of physicsnemo.optim);
optim.params: extra keyword arguments of its constructor (e.g. {"fused": true}, {"betas": [0.9, 0.99]}).
The schedule is stepped once per epoch; an epoch is a fixed number of steps (data.steps_per_epoch), so this is
the per-step decay of the PhysicsNeMo examples with a coarser staircase.
"""

import importlib

import torch

BUILT_IN = dict(adam=torch.optim.Adam, adamw=torch.optim.AdamW)


def optimiser_class(name):
    if name in BUILT_IN:
        return BUILT_IN[name]
    if ":" in name:
        mod, cls = name.split(":", 1)
        return getattr(importlib.import_module(mod), cls)
    raise ValueError("optim.type: adam | adamw | \"module:Class\"")


def build(model, cfg):
    kw = dict(lr=cfg.lr)
    if cfg.weight_decay:
        kw["weight_decay"] = cfg.weight_decay
    kw.update(cfg.params or {})
    opt = optimiser_class(cfg.type)(model.parameters(), **kw)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.epochs - 1, 1)) if cfg.lr_final else 1.0
    return opt, torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
