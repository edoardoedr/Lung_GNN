"""Physics losses on the FEM's own residual (eurelaps_lung.fem.torch_physics.CollapseResidual; GNN_PLAN.md 7.2,
7.3, 8): one residual per lung (cached in the StaticStore), a loop over the graphs of the batch.

    physics_residual   mean over free nodes of |R_i / K_ii|^2 / sigma^2 (Jacobi scaling: R / K_ii is in mm)
    admissibility      penalty on J < phi + margin (the FEM rejects J <= phi; J^(-2/3) is NaN at J <= 0)

A graph with an inverted tet (J <= J_INVERTED) has no residual (the material is not defined there, and its NaN
would poison the gradient of the whole batch): physics_residual skips it and counts it (`skipped_graphs`, and
`skipped_fraction` of the batch's graphs); the admissibility term, finite for any field (det F only), is what
brings such fields back: without it those graphs get no physics gradient at all.
"""

from dataclasses import dataclass

import torch

from ..registry import LOSSES
from .base import LossTerm

DTYPES = dict(float32=torch.float32, float64=torch.float64)
J_INVERTED = 1e-6


class _PerGraph(LossTerm):
    needs_target = False

    def _dtype(self):
        d = getattr(self.params, "dtype", None)
        return DTYPES[d] if d else (self.dtype or torch.float32)

    def residual(self, key):
        return self.store.residual(key, self.device, self._dtype(), getattr(self.params, "barrier_floor", None))

    def residual_variant(self):
        return self._dtype(), getattr(self.params, "barrier_floor", None)


@LOSSES.register("physics_residual")
class PhysicsResidual(_PerGraph):
    @dataclass
    class Params:
        scaling: str = "jacobi"       # jacobi | none
        scale_mm: float = 10.0
        barrier_floor: float | None = 1e-3   # J - phi clamped from below: a finite barrier for any field
        dtype: str | None = None      # null: the training dtype

        def __post_init__(self):
            if self.scaling not in ("jacobi", "none"):
                raise ValueError("scaling: jacobi | none")

    def __call__(self, U, batch):
        dt = self._dtype()
        losses, r_mm, skipped = [], [], 0
        for info, Ug in zip(batch.graphs, batch.split(U)):
            res = self.residual(info.key)
            nu = info.load.nu
            with torch.no_grad():
                _, J = res.fem.deformation_gradient(Ug.detach().to(dt))
            if bool((J <= J_INVERTED).any()):
                skipped += 1
                continue
            R = res.residual(Ug.to(dt), info.q_tri, nu, info.body, info.body_direction.numpy())
            r = R[res.free]
            if self.params.scaling == "jacobi":
                r = r / self.store.jacobi(info.key, nu, self.device, dt, getattr(self.params, "barrier_floor", None))[res.free]
            losses.append((r ** 2).sum(dim=1).mean() / self.params.scale_mm ** 2)
            with torch.no_grad():
                r_mm.append(float(r.norm(dim=1).mean()))
        frac = skipped / max(len(batch.graphs), 1)
        if not losses:                                          # every graph inverted: no physics gradient
            return U.sum() * 0.0, dict(residual_mm=float("nan"), skipped_graphs=skipped, skipped_fraction=frac)
        loss = torch.stack(losses).mean().to(U.dtype)
        return loss, dict(residual_mm=sum(r_mm) / len(r_mm), skipped_graphs=skipped, skipped_fraction=frac)


@LOSSES.register("admissibility")
class Admissibility(_PerGraph):
    @dataclass
    class Params:
        margin: float = 0.01          # penalise J < phi + margin

    def __call__(self, U, batch):
        losses, below = [], 0
        for info, Ug in zip(batch.graphs, batch.split(U)):
            res = self.residual(info.key)
            phi = res.barrier[0] if res.barrier is not None else 0.0
            _, J = res.fem.deformation_gradient(Ug.to(self._dtype()))
            v = torch.relu(phi + self.params.margin - J) / self.params.margin
            losses.append((v ** 2).mean())
            below += int((J <= phi).sum())
        return torch.stack(losses).mean().to(U.dtype), dict(tets_below_phi=below)
