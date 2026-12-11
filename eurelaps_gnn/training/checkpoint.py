"""Checkpoints: the model (type, Params, FeatureSpec, weights with the normaliser), the optimiser, the scheduler,
the loss state (the balancer), the random states, the epoch, the versions (GNN_PLAN.md 9)."""

import random

import numpy as np
import torch

from ..versions import all_versions


def rng_state():
    s = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    if not s:
        return
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if "cuda" in s and torch.cuda.is_available() and len(s["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(s["cuda"])


def save(path, model, optimizer, scheduler, epoch, best, extra=None, loss_state=None):
    """epoch: the last completed epoch (a resume starts at epoch + 1)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(dict(model=model.describe(), model_state=model.state_dict(),
                    optimizer=optimizer.state_dict() if optimizer is not None else None,
                    scheduler=scheduler.state_dict() if scheduler is not None else None,
                    loss_state=loss_state, rng=rng_state(),
                    epoch=epoch, best=best, versions=all_versions(), extra=extra or {}), tmp)
    tmp.replace(path)
    return path


def load(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def normaliser_state(state):
    """The normaliser buffers of a checkpoint's model state (keys 'norm.*')."""
    return {k[len("norm."):]: v for k, v in state["model_state"].items() if k.startswith("norm.")}
