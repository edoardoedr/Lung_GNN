"""metrics: (U, Batch) -> per-graph numbers (registry METRICS), aggregated by training / evaluation.

    nodal_error              |U - U_FEM| on the free nodes: mean, max; surface mean (mm)
    collapse_percent_error   collapse % of the predicted surface - that of the FEM (points)
    surface_distance         ASSD between the predicted and the FEM's deformed surfaces (mm): the shape alone,
                             blind to points sliding along the surface (eurelaps_lung's assd, as against the real lungs)
    admissibility            J_min, tets below phi, tets inverted (CollapseResidual.diagnostics)
    physics_residual         mean |R / K_ii| on the free nodes (mm)
"""

from dataclasses import dataclass

import torch

from ..registry import METRICS


class Metric:
    @dataclass
    class Params:
        pass

    needs_target = True

    def __init__(self, params, store=None, device="cpu", dtype=None):
        self.params, self.store, self.device, self.dtype = params, store, device, dtype

    def residual_variant(self):
        """The (dtype, barrier_floor) of the CollapseResidual this metric asks the store for; None: none."""
        return None

    def __call__(self, U, batch):
        """{name: [value per graph]}."""
        raise NotImplementedError


def signed_volume(P, tris):
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    return (a * torch.cross(b, c, dim=1)).sum() / 6.0


@METRICS.register("nodal_error")
class NodalError(Metric):
    def __call__(self, U, batch):
        out = dict(mean=[], max=[], surface_mean=[])
        for Ug, yg, fr, sf in zip(batch.split(U), batch.split(batch.y), batch.split(batch.free), batch.split(batch.surface)):
            d = (Ug - yg.to(U.dtype)).norm(dim=1)
            out["mean"].append(float(d[fr].mean()))
            out["max"].append(float(d[fr].max()))
            out["surface_mean"].append(float(d[fr & sf].mean()))
        return out


@METRICS.register("collapse_percent_error")
class CollapsePercentError(Metric):
    def __call__(self, U, batch):
        out = dict(abs=[], signed=[], fem=[])
        for info, Ug, yg in zip(batch.graphs, batch.split(U), batch.split(batch.y)):
            s = self.store.get(*info.key)
            X = s.pos.to(U.device, torch.float64)
            sn, tris = s.surf_node.to(U.device), s.tris.to(U.device)
            V0 = signed_volume(X[sn], tris)
            cp = lambda W: float(100.0 * (1.0 - signed_volume((X + W.double())[sn], tris) / V0))
            p, f = cp(Ug.detach()), cp(yg)
            out["abs"].append(abs(p - f))
            out["signed"].append(p - f)
            out["fem"].append(f)
        return out


@METRICS.register("surface_distance")
class SurfaceDistance(Metric):
    def __call__(self, U, batch):
        from eurelaps_lung.fem.geometry import assd

        out = dict(assd=[])
        for info, Ug, yg in zip(batch.graphs, batch.split(U), batch.split(batch.y)):
            s = self.store.get(*info.key)
            X = s.pos.double().numpy()
            sn, tris = s.surf_node.numpy(), s.tris.numpy()
            P = (X + Ug.detach().double().cpu().numpy())[sn]
            Q = (X + yg.double().cpu().numpy())[sn]
            out["assd"].append(assd(P, Q, tris))
        return out


@METRICS.register("admissibility")
class AdmissibilityMetric(Metric):
    needs_target = False

    def residual_variant(self):
        return self.dtype or torch.float32, None

    def __call__(self, U, batch):
        out = dict(J_min=[], tets_below_phi=[], tets_inverted=[])
        for info, Ug in zip(batch.graphs, batch.split(U)):
            res = self.store.residual(info.key, self.device, self.dtype or torch.float32)
            d = res.diagnostics(Ug.detach().to(res.fem.dtype))
            out["J_min"].append(d["J_min"])
            out["tets_below_phi"].append(d.get("tets_below_phi", 0))
            out["tets_inverted"].append(d["tets_inverted"])
        return out


@METRICS.register("physics_residual")
class PhysicsResidualMetric(Metric):
    needs_target = False

    @dataclass
    class Params:
        barrier_floor: float | None = 1e-3

    def residual_variant(self):
        return self.dtype or torch.float32, self.params.barrier_floor

    def __call__(self, U, batch):
        # mean_mm is NaN on a graph with an inverted tet (no residual there) and the aggregates skip NaN:
        # `undefined` (1 per such graph; its mean = their share) says how many the mean leaves out
        out = dict(mean_mm=[], undefined=[])
        dt = self.dtype or torch.float32
        for info, Ug in zip(batch.graphs, batch.split(U)):
            res = self.store.residual(info.key, self.device, dt, self.params.barrier_floor)
            with torch.no_grad():
                _, J = res.fem.deformation_gradient(Ug.detach().to(dt))
                if bool((J <= 1e-6).any()):                     # inverted: the residual is not defined
                    out["mean_mm"].append(float("nan"))
                    out["undefined"].append(1.0)
                    continue
                R = res.residual(Ug.detach().to(dt), info.q_tri, info.load.nu, info.body, info.body_direction.numpy())
                r = R[res.free] / self.store.jacobi(info.key, info.load.nu, self.device, dt,
                                                          self.params.barrier_floor)[res.free]
            out["mean_mm"].append(float(r.norm(dim=1).mean()))
            out["undefined"].append(0.0)
        return out
