"""The data types between the packages (GNN_PLAN.md 15.2). Every package speaks only these.

    LungStatic   one prepared lung (static.npz): the graph and the per-lung geometry, loaded once per process
    Load         one sample's load: what the FEM was given (dimensionless, GNN_PLAN.md 1)
    Sample       a lung + a load (+ the FEM displacement, None for physics-only training)
    GraphInfo    what a batch keeps of each sample for the losses / metrics (no static arrays: the main
                 process has its own LungStatic per lung, data.static.StaticStore)
    Batch        several samples, graphs concatenated
"""

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

TURNS = ("inflated", "collapsing")


@dataclass
class LungStatic:
    lung_id: str
    folder: Path
    pos: Tensor                   # (n, 3) reference nodes, mm, LPS (float32)
    edge_index: Tensor            # (2, E) tet edges, both directions (int64)
    node_type: Tensor             # (n,) 0 interior, 1 free surface, 2 clamped
    tets: Tensor                  # (m, 4)
    faces: Tensor                 # (T, 3) surface triangles as volume node indices
    tris: Tensor                  # (T, 3) surface triangles as surface point indices
    surf_node: Tensor             # (N,) volume node of each surface point
    clamped_tri: Tensor           # (T,) bool
    normal: Tensor                # (n, 3) area-weighted vertex normal on surface nodes, 0 inside
    area_node: Tensor             # (n,) a third of the adjacent free triangle areas
    vol_node: Tensor              # (n,) a quarter of the adjacent tet volumes
    wall_gap: Tensor              # (n,) phi(X) - allow on surface nodes (mm, < 0 inside the wall), 0 inside
    wall_dir: Tensor              # (n, 3) grad phi on surface nodes, 0 inside
    hilum_dist: Tensor            # (n,) graph distance to the nearest clamped node (mm)
    hilum_center: Tensor          # (3,)
    tri_centroid: np.ndarray      # (T, 3) float64: the gravity term (eurelaps_lung.fem.load.gravity_terms)
    tri_area: np.ndarray          # (T,) float64
    phi: float                    # compression limit (barrier phi; 0 = none)
    side: str                     # left | right
    patient_id: str
    dataset: str
    scanner: str | None
    sign: float                   # sign_check of the torch core (+1)
    config_path: Path             # its eurelaps_lung config (lung.json)
    versions: dict = field(default_factory=dict)
    model: str = "fast"           # eurelaps_lung model: fast | fraction (the trees as a stiffness per tet)
    tet_scale: Tensor | None = None           # (m,) stiffness factor per tet (1 = parenchyma; fraction: up to 100)
    node_log_stiffness: Tensor | None = None  # (n,) log of the volume-weighted mean tet_scale around the node
    edge_log_stiffness: Tensor | None = None  # (E,) log of the mean tet_scale of the tets holding the edge
    mirrored: bool = False        # an augmented copy (GNN_PLAN.md 3.3)

    @property
    def n_nodes(self):
        return int(self.pos.shape[0])

    @property
    def key(self):
        return (self.lung_id, self.mirrored)

    @property
    def free_tri(self):
        return ~self.clamped_tri.numpy()


@dataclass
class Load:
    q0: float                     # uniform p / E of the run
    s_g: float                    # gravity slope rho g L / E
    lam: float                    # frame fraction (the sample's load is lam * (q0 + s_g hn), body lam * s_g)
    e_ref: tuple                  # gravity direction of the CT (LPS, unit)
    e_col: tuple                  # gravity direction of the collapse
    turn: str                     # inflated | collapsing
    nu: float

    def __post_init__(self):
        if self.turn not in TURNS:
            raise ValueError("turn: %s" % " | ".join(TURNS))

    def mirrored(self):
        """The load of the mirrored lung (x -> -x)."""
        f = lambda e: (-e[0], e[1], e[2])
        return Load(self.q0, self.s_g, self.lam, f(self.e_ref), f(self.e_col), self.turn, self.nu)


@dataclass
class Sample:
    static: LungStatic
    load: Load
    U: Tensor | None              # (n, 3) FEM nodal displacement (mm); None: no target
    meta: dict = field(default_factory=dict)   # run seed, frame, volume ratio, J_min, ...


@dataclass
class GraphInfo:
    key: tuple                    # (lung_id, mirrored): data.static.StaticStore[key] in the main process
    load: Load
    q_tri: Tensor                 # (T,) p / E per surface triangle (NaN on clamped), as load.Level.q_tri
    body: float                   # body-force magnitude (lam s_g when there is one, else 0)
    body_direction: Tensor        # (3,) (e_B - e_A) / L
    meta: dict = field(default_factory=dict)


@dataclass
class Batch:
    x: Tensor                     # (N, C_node) node features (FeatureSpec order), not normalised
    edge_attr: Tensor             # (E, C_edge)
    edge_index: Tensor            # (2, E) with node offsets
    graph: Tensor                 # (N,) graph index of each node
    ptr: Tensor                   # (B + 1,) node offsets
    clamped: Tensor               # (N,) bool
    free: Tensor                  # (N,) bool: not clamped
    surface: Tensor               # (N,) bool
    globals: Tensor               # (B, C_glob) the load per graph
    y: Tensor | None              # (N, 3) target displacement (mm), or None
    graphs: list                  # GraphInfo per graph
    spec_id: str = ""             # FeatureSpec.id the features were built with
    # the geometry in physical units, for the models that work on coordinates (operators): None in a batch built
    # without it (`geometry` says so); the normalised channels of x lose the lung's size
    pos: Tensor | None = None     # (N, 3) reference nodes relative to the hilum centre, mm, LPS axes
    vol: Tensor | None = None     # (N,) nodal volume, mm3 (a quarter of the adjacent tets)
    origin: Tensor | None = None  # (B, 3) the hilum centre in the lung's frame, mm: pos + origin = LungStatic.pos
    box: Tensor | None = None     # (B, 2, 3) bounding box (min, max) of each graph's pos, mm

    @property
    def num_graphs(self):
        return len(self.graphs)

    def split(self, t):
        """A node tensor (N, ...) -> list of per-graph tensors."""
        p = self.ptr.tolist()
        return [t[p[i]:p[i + 1]] for i in range(len(p) - 1)]

    def geometry(self, *names):
        """The physical geometry tensors asked for (pos, vol, origin, box); an error if the batch has none."""
        out = [getattr(self, n) for n in names]
        missing = [n for n, t in zip(names, out) if t is None]
        if missing:
            raise ValueError("the batch has no %s: build it with data.dataset.sample_item + collate" % ", ".join(missing))
        return out[0] if len(out) == 1 else out

    def to(self, device, dtype=None):
        """Every tensor on `device`, the floating point ones in `dtype`."""
        def mv(t):
            t = t.to(device)
            return t.to(dtype) if dtype is not None and t.is_floating_point() else t
        return replace(self, **{f.name: mv(getattr(self, f.name)) for f in fields(self)
                                if isinstance(getattr(self, f.name), Tensor)})
