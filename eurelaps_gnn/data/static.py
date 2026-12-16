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
        sign=float(info["sign"]), config_path=folder / "lung.json", versions=versions,
        model=info.get("model", "fast"), **stiffness_arrays(a))


def stiffness_arrays(a):
    """tet_scale, node_log_stiffness, edge_log_stiffness of static.npz (static_version 2); a version-1 file (the
    fast model only) gets ones / zeros."""
    m, n, e = len(a["tets"]), len(a["pos"]), np.asarray(a["edge_index"]).shape[1]
    get = lambda k, default: torch.as_tensor(np.asarray(a[k] if k in a else default), dtype=torch.float32)
    return dict(tet_scale=get("tet_scale", np.ones(m)), node_log_stiffness=get("node_log_stiffness", np.zeros(n)),
                edge_log_stiffness=get("edge_log_stiffness", np.zeros(e)))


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


def model_of(cfg):
    """The eurelaps_lung model of a lung's config: "fast" (the lung alone) or "fraction" (the trees as a per-tet
    stiffness factor, predict.MODEL_PRESETS); "conforming" (the trees as tets of their own) is refused."""
    if getattr(cfg, "model", "fast") == "fast":
        return "fast"
    if getattr(cfg, "representation", None) == "fraction":
        return "fraction"
    return getattr(cfg, "representation", None) or "conforming"


def require_supported(cfg, where):
    """The GNN is a surrogate of eurelaps_lung's fast model (the lung alone) and of its fraction model (airways,
    arteries, veins as a stiffness factor per tet on the standard mesh: tet_scale in static.npz, the features
    "stiffness" of spec v2, the residual with the same factors). The conforming model (refined mesh, tets with a
    material of their own: CollapseResidual takes no structure_materials) is refused."""
    m = model_of(cfg)
    if m not in ("fast", "fraction"):
        raise ValueError("%s: model %s, representation %s (structures with a material of their own: %s); the GNN "
                         "covers the fast and fraction models only" % (where, cfg.model, m,
                                                                       ", ".join(cfg.own_materials)))
    return cfg


def tet_scale_of(cfg, problem):
    """The stiffness factor per tet of the lung's model (n_tets,): ones for fast; for fraction eurelaps_lung's
    1 + sum (E_ratio - 1) phi (structure_grid.fraction_scale on the solver option the FEM uses)."""
    n = len(problem.tets)
    if model_of(require_supported(cfg, cfg.patient)) == "fast":
        return np.ones(n)
    from eurelaps_lung.fem.structure_grid import fraction_scale
    from eurelaps_lung.fem.structures import solver_fraction
    scale = np.asarray(fraction_scale(problem, solver_fraction(cfg))[0], float)
    if scale.shape != (n,):
        raise ValueError("%s: tet_scale %s for %d tets" % (cfg.patient, scale.shape, n))
    return scale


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
            self._cfg[lung_id] = require_supported(load_config(self.folders[lung_id] / "lung.json"), lung_id)
        return self._cfg[lung_id]

    def problem(self, lung_id, mirrored=False):
        from eurelaps_lung.fem.problem import CollapseProblem
        p = CollapseProblem.load(self.eurelaps_config(lung_id).setup_dir / "problem.npz")
        return mirror_problem(p) if mirrored else p

    def residual(self, key, device="cpu", dtype=torch.float32, barrier_floor=None):
        """CollapseResidual of a lung (cached per key, device, dtype, barrier_floor). The fraction model's stiffness
        factors are given (static.npz tet_scale): eurelaps_lung would compute them from the trees' surfaces, which
        are not where a mirrored lung is."""
        ck = (tuple(key), str(device), dtype, barrier_floor)
        if ck not in self._residual:
            from eurelaps_lung.fem.torch_physics import CollapseResidual
            lung_id, mirrored = key
            s = self.get(lung_id, mirrored)
            kw = {}
            if s.tet_scale is not None and bool((s.tet_scale != 1.0).any()):
                kw["tet_scale"] = s.tet_scale.double().numpy()
            self._residual[ck] = CollapseResidual.from_config(
                self.eurelaps_config(lung_id), self.problem(lung_id, mirrored), s.sign, device, dtype, barrier_floor,
                **kw)
        return self._residual[ck]

    def jacobi(self, key, nu, device="cpu", dtype=torch.float32):
        """(n, 3) diagonal stiffness at rest (R / jacobi = mm), cached per key and nu."""
        ck = (tuple(key), round(float(nu), 9), str(device), dtype)
        if ck not in self._jacobi:
            self._jacobi[ck] = self.residual(key, device, dtype).jacobi_scale(float(nu)).detach()
        return self._jacobi[ck]
