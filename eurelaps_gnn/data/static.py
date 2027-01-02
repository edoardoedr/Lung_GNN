"""Prepared lungs in memory: static.npz -> LungStatic (once per process), their mirrored copies, and the
FEM residual of each (eurelaps_lung.fem.torch_physics.CollapseResidual, for the physics losses and metrics)."""

import collections
import copy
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


def to_device(obj, device, _memo=None):
    """A copy of a CollapseResidual (or any eurelaps_lung object: TorchFEM, TorchWallField, ...) with its tensors on
    `device`: tensors moved, torch.device attributes replaced, eurelaps_lung objects, dicts, lists and tuples copied
    and walked; everything else shared (floats, numpy arrays, options). The copy computes what a residual built on
    the device computes (tests/test_losses.py)."""
    memo = {} if _memo is None else _memo
    if id(obj) in memo:
        return memo[id(obj)]
    if isinstance(obj, torch.Tensor):
        out = obj.to(device, non_blocking=True)
    elif isinstance(obj, torch.device):
        out = torch.device(device)
    elif isinstance(obj, dict):
        out = {k: to_device(v, device, memo) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        out = type(obj)(to_device(v, device, memo) for v in obj)
    elif type(obj).__module__.startswith("eurelaps_lung") and hasattr(obj, "__dict__"):
        out = copy.copy(obj)
        memo[id(obj)] = out
        for k, v in vars(obj).items():
            setattr(out, k, to_device(v, device, memo))
        return out
    else:
        out = obj
    memo[id(obj)] = out
    return out


class _LRU(collections.OrderedDict):
    """A dict that keeps its last `cap` used entries (cap None: all)."""

    def __init__(self, cap=None):
        super().__init__()
        self.cap = None if cap is None else max(int(cap), 1)

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = self[key] = make()
        while self.cap is not None and len(self) > self.cap:
            self.popitem(last=False)
        return value


def residual_bytes(obj, _seen=None):
    """Bytes of the tensors and numpy arrays of a CollapseResidual (walked as to_device walks it), each counted once."""
    seen = set() if _seen is None else _seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return obj.untyped_storage().nbytes()
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(residual_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(residual_bytes(v, seen) for v in obj)
    if type(obj).__module__.startswith("eurelaps_lung") and hasattr(obj, "__dict__"):
        return sum(residual_bytes(v, seen) for v in vars(obj).values())
    return 0


def residual_ram(store, train_keys, val_keys, train_variants, val_variants, device, probe=3):
    """The RAM a training's residuals will take in the store: {entries, kept, bytes_each, total, cap}, or None when
    none goes to RAM (no term asks for one, or they are built on the GPU: device_residuals None).

    train_keys: the (lung_id, mirrored) the loss sees; val_keys: the validation's (loss and metrics). *_variants:
    the (dtype, barrier_floor) the terms ask for (each a residual of its own). bytes_each: the largest of `probe`
    residuals built now, on lungs spread over the keys (they stay in the store: the training reuses them). The Jacobi
    scalings of physics_residual ((n, 3) per lung and nu) are left out."""
    tv = {v for v in train_variants if v is not None}
    vv = tv | {v for v in val_variants if v is not None}
    if torch.device(device).type != "cpu" and not store._lru_on_device(device):
        return None
    entries = len(train_keys) * len(tv) + len(val_keys) * len(vv)
    if not entries:
        return None
    keys = list(train_keys) if tv else list(val_keys)
    dtype, floor = sorted(tv or vv, key=str)[0]
    picks = [keys[round(i * (len(keys) - 1) / max(probe - 1, 1))] for i in range(min(probe, len(keys)))]
    each = max(residual_bytes(store.residual(k, "cpu", dtype, floor)) for k in dict.fromkeys(picks))
    cap = store._residual.cap
    kept = entries if cap is None else min(entries, cap)
    return dict(entries=entries, kept=kept, bytes_each=each, total=kept * each, cap=cap)


class StaticStore:
    """The lungs of a process by (lung_id, mirrored), and their FEM residuals by device / dtype.

    device_residuals: None = every residual built on its device and kept there (the evaluations: a few lungs);
    N = residuals built once on the CPU (RAM) and copied to the device on use, the last N used kept there (LRU),
    with their Jacobi scalings. A training on ~1000 lungs, mirrored, needs ~1900 residuals of ~32 MB (the wall
    grid): 60 GB on the GPU otherwise.
    static_cache: the lungs kept (LRU, None = all): ~535 B per node (10 mm 0.6 MB, 3.5 mm ~8 MB, mirrored the
    same again), reloaded in ~10 ms at 10 mm; every DataLoader worker holds its own store.
    residual_cache: the residuals kept in RAM (LRU, None = all): a rebuild costs ~1 s at 10 mm, more at 3.5 mm."""

    def __init__(self, folders, device_residuals=None, static_cache=None, residual_cache=None):
        self.folders = {k: Path(v) for k, v in folders.items()}
        self._static, self._residual, self._jacobi = _LRU(static_cache), _LRU(residual_cache), _LRU(residual_cache)
        self._cfg = {}
        self.device_residuals = device_residuals
        self._on_device, self._jacobi_device = _LRU(device_residuals), _LRU(device_residuals)

    def __contains__(self, lung_id):
        return lung_id in self.folders

    def ids(self):
        return list(self.folders)

    def get(self, lung_id, mirrored=False):
        key = (lung_id, bool(mirrored))
        return self._static.get_or(key, lambda: mirror_static(self.get(lung_id)) if mirrored
                                   else load_static(self.folders[lung_id]))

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
        if self._lru_on_device(device):
            dk = (tuple(key), str(device), dtype, barrier_floor)
            return self._on_device.get_or(dk, lambda: to_device(self.residual(key, "cpu", dtype, barrier_floor),
                                                                device))

        def build():
            from eurelaps_lung.fem.torch_physics import CollapseResidual
            lung_id, mirrored = key
            s = self.get(lung_id, mirrored)
            kw = {}
            if s.tet_scale is not None and bool((s.tet_scale != 1.0).any()):
                kw["tet_scale"] = s.tet_scale.double().numpy()
            return CollapseResidual.from_config(
                self.eurelaps_config(lung_id), self.problem(lung_id, mirrored), s.sign, device, dtype, barrier_floor,
                **kw)
        return self._residual.get_or((tuple(key), str(device), dtype, barrier_floor), build)

    def _lru_on_device(self, device):
        return self.device_residuals is not None and torch.device(device).type != "cpu"

    def jacobi(self, key, nu, device="cpu", dtype=torch.float32, barrier_floor=None):
        """(n, 3) diagonal stiffness at rest (R / jacobi = mm), cached per key and nu. barrier_floor: the caller's,
        so the residual it already holds is used (at rest the barrier is off: the value does not depend on it)."""
        ck = (tuple(key), round(float(nu), 9), str(device), dtype)
        cache = self._jacobi_device if self._lru_on_device(device) else self._jacobi   # bounded as the residuals
        return cache.get_or(ck, lambda: self.residual(key, device, dtype, barrier_floor)
                            .jacobi_scale(float(nu)).detach())
