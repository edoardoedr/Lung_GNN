"""Data loss (experiment 1, GNN_PLAN.md 7.1): masked, weighted MSE against the FEM displacement."""

from dataclasses import dataclass

import torch

from ..registry import LOSSES
from .base import LossTerm


@LOSSES.register("data_mse")
class DataMSE(LossTerm):
    @dataclass
    class Params:
        scale_mm: float = 10.0        # sigma: the loss is |U - U_FEM|^2 / sigma^2
        surface_weight: float = 1.0   # weight of the surface nodes (the surface is compared with the real lung)

    def __call__(self, U, batch):
        if batch.y is None:
            raise ValueError("data_mse needs FEM targets (data.source online | cache)")
        m = batch.free
        w = torch.where(batch.surface, self.params.surface_weight, 1.0).to(U.dtype)[m]
        d2 = ((U[m] - batch.y[m].to(U.dtype)) ** 2).sum(dim=1)
        loss = (w * d2).sum() / w.sum() / self.params.scale_mm ** 2
        with torch.no_grad():
            rmse = d2.mean().sqrt()
        return loss, dict(rmse_mm=float(rmse))
