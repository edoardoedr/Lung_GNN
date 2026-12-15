"""Prepared lungs in memory: static.npz -> LungStatic (once per process), their mirrored copies, and the
FEM residual of each (eurelaps_lung.fem.torch_physics.CollapseResidual, for the physics losses and metrics)."""

import dataclasses
import glob
import json
import logging
from pathlib import Path

import numpy as np
import torch

from ..types import LungStatic

log = logging.getLogger(__name__)


def find_lungs(patterns, base=None, exclude=()):
    """Folders of prepared lungs (with static.npz) matching the globs; {lung_id: folder}, sorted."""
    out = {}
    for pat in patterns:
        p = Path(pat)
        if base is not None and not p.is_absolute():
            p = Path(base) / p
        for f in sorted(glob.glob(str(p))):
            f = Path(f)
            if (f / "static.npz").is_file():
                out[f.name] = f.resolve()
    for x in exclude:
        out.pop(x, None)
    return dict(sorted(out.items()))


def load_static(folder):
    folder = Path(folder)
    with np.load(folder / "static.npz") as d:
        a = {k: d[k] for k in d.files}
    versions = {}
    rep = folder / "prepare_report.json"
    if rep.is_file():
        versions = json.loads(rep.read_text()).get("versions", {})
    return static_from_arrays(a, folder, versions)


def static_from_arrays(arrays, folder, versions=None):
    """LungStatic from the arrays of static.npz (prepare/static.build_static: a file, or built in memory by the
    prediction, inference/)."""
    a = dict(arrays)
    info = json.loads(str(a.pop("info")))
    folder = Path(folder)
    versions = versions or {}
    t = lambda k, dt=torch.float32: torch.as_tensor(np.asarray(a[k])).to(dt)
    i64 = torch.int64
    return LungStatic(
        lung_id=info["lung_id"], folder=folder, pos=t("pos"), edge_index=t("edge_index", i64),
        node_type=t("node_type", i64), tets=t("tets", i64), faces=t("faces", i64), tris=t("tris", i64),
        surf_node=t("surf_node", i64), clamped_tri=t("clamped_tri", torch.bool), normal=t("normal"),
        area_node=t("area_node"), vol_node=t("vol_node"), wall_gap=t("wall_gap"), wall_dir=t("wall_dir"),
        hilum_dist=t("hilum_dist"), hilum_center=t("hilum_center"), tri_centroid=a["tri_centroid"].astype(float),
        tri_area=a["tri_area"].astype(float), phi=float(info["phi"]), side=info["side"],
        patient_id=info["patient_id"], dataset=info["dataset"], scanner=info.get("scanner"),
        sign=float(info["sign"]), config_path=folder / "lung.json", versions=versions)


# ---- mirror left <-> right (x -> -x in LPS; GNN_PLAN.md 3.3) ----
FLIP = np.array([-1.0, 1.0, 1.0])


def _swap(a):
    """Reverse the orientation of tets / triangles (swap the last two columns' order) to keep volumes > 0."""
    a = a.clone() if isinstance(a, torch.Tensor) else a.copy()
    a[:, [1, 2]] = a[:, [2, 1]]
    return a


def mirror_static(s):
    f = torch.as_tensor(FLIP, dtype=torch.float32)
    return dataclasses.replace(
        s, pos=s.pos * f, tets=_swap(s.tets), faces=_swap(s.faces), tris=_swap(s.tris), normal=s.normal * f,
        wall_dir=s.wall_dir * f, hilum_center=s.hilum_center * f, tri_centroid=s.tri_centroid * FLIP,
        side="right" if s.side == "left" else "left", mirrored=True)


def mirror_problem(problem):
    """The mirrored eurelaps_lung CollapseProblem (mesh, wall, wall field, target)."""
    p = dataclasses.replace(problem)
    p.nodes = problem.nodes * FLIP
    p.tets = _swap(np.asarray(problem.tets))
    p.tris = _swap(np.asarray(problem.tris))
    if len(problem.wall_tris):
        p.wall_points = problem.wall_points * FLIP
        p.wall_tris = _swap(np.asarray(problem.wall_tris))
    if problem.wall_grid.size:
        g = np.asarray(problem.wall_grid)
        p.wall_grid = np.ascontiguousarray(g[::-1])
        o = np.array(problem.wall_origin, float).copy()
        o[0] = -(o[0] + (g.shape[0] - 1) * float(problem.wall_spacing))
        p.wall_origin = o
    if len(problem.target_points):
        p.target_points = problem.target_points * FLIP
        p.target_tris = _swap(np.asarray(problem.target_tris))
    if len(problem.target):
        p.target = problem.target * FLIP
    return p


def require_fast(cfg, where):
    """The GNN is a surrogate of eurelaps_lung's fast model (the lung alone): a lung whose config gives a structure
    a material of its own (the accurate model, eurelaps_lung >= 0.5.0) is refused. Its mesh (conforming: refined
    and tagged tetrahedra) or stiffness (fraction: per-tet scale from the structures) is not in the features, the
    mirror or the residual (CollapseResidual takes structure_fraction but not structure_materials)."""
    if getattr(cfg, "model", "fast") != "fast":
        raise ValueError("%s: model %s (structures with a material of their own: %s); the GNN covers the fast model "
                         "only" % (where, cfg.model, ", ".join(cfg.own_materials)))
    return cfg


class StaticStore:
    """The lungs of a process by (lung_id, mirrored), and their FEM residuals by device / dtype."""

    def __init__(self, folders):
        self.folders = {k: Path(v) for k, v in folders.items()}
        self._static, self._residual, self._jacobi, self._cfg = {}, {}, {}, {}

    def __contains__(self, lung_id):
        return lung_id in self.folders

    def ids(self):
        return list(self.folders)

    def get(self, lung_id, mirrored=False):
        key = (lung_id, bool(mirrored))
        if key not in self._static:
            if mirrored:
                self._static[key] = mirror_static(self.get(lung_id))
            else:
                self._static[key] = load_static(self.folders[lung_id])
        return self._static[key]

    def __getitem__(self, key):
        return self.get(*key) if isinstance(key, tuple) else self.get(key)

    def eurelaps_config(self, lung_id):
        if lung_id not in self._cfg:
            from eurelaps_lung.config import load_config
            self._cfg[lung_id] = require_fast(load_config(self.folders[lung_id] / "lung.json"), lung_id)
        return self._cfg[lung_id]

    def problem(self, lung_id, mirrored=False):
        from eurelaps_lung.fem.problem import CollapseProblem
        p = CollapseProblem.load(self.eurelaps_config(lung_id).setup_dir / "problem.npz")
        return mirror_problem(p) if mirrored else p

    def residual(self, key, device="cpu", dtype=torch.float32, barrier_floor=None):
        """CollapseResidual of a lung (cached per key, device, dtype, barrier_floor)."""
        ck = (tuple(key), str(device), dtype, barrier_floor)
        if ck not in self._residual:
            from eurelaps_lung.fem.torch_physics import CollapseResidual
            lung_id, mirrored = key
            s = self.get(lung_id, mirrored)
            self._residual[ck] = CollapseResidual.from_config(
                self.eurelaps_config(lung_id), self.problem(lung_id, mirrored), s.sign, device, dtype, barrier_floor)
        return self._residual[ck]

    def jacobi(self, key, nu, device="cpu", dtype=torch.float32):
        """(n, 3) diagonal stiffness at rest (R / jacobi = mm), cached per key and nu."""
        ck = (tuple(key), round(float(nu), 9), str(device), dtype)
        if ck not in self._jacobi:
            self._jacobi[ck] = self.residual(key, device, dtype).jacobi_scale(float(nu)).detach()
        return self._jacobi[ck]
