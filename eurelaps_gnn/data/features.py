"""Network inputs from (LungStatic, Load), following a versioned FeatureSpec (GNN_PLAN.md 5.2, 5.3, 15.5).

The gravity part is the FEM's own code: eurelaps_lung.config.released_direction (which gradient the collapse
releases) and eurelaps_lung.fem.load.gravity_terms (hn per triangle, extent L, body-force direction), as in
LoadModel. A sample's load is q_tri = lam (q0 + s_g hn) on the free triangles and the body force
lam s_g body_direction per unit volume (only with turn "collapsing" and different positions).

Adding a feature: one function in NODE / EDGE / GLOBAL and a new spec version in SPECS (old checkpoints keep
their own spec).
"""

from dataclasses import dataclass

import numpy as np
import torch

from ..types import GraphInfo


@dataclass(frozen=True)
class FeatureSpec:
    version: int
    node: tuple
    edge: tuple
    globals: tuple

    @property
    def id(self):
        return "v%d:%s|%s|%s" % (self.version, ",".join(self.node), ",".join(self.edge), ",".join(self.globals))

    def node_dim(self):
        return sum(NODE_DIMS[k] for k in self.node)

    def edge_dim(self):
        return sum(EDGE_DIMS[k] for k in self.edge)

    def global_dim(self):
        return sum(GLOBAL_DIMS[k] for k in self.globals)

    def to_dict(self):
        return dict(version=self.version, node=list(self.node), edge=list(self.edge), globals=list(self.globals))

    @classmethod
    def from_dict(cls, d):
        return cls(int(d["version"]), tuple(d["node"]), tuple(d["edge"]), tuple(d["globals"]))


SPECS = {
    1: FeatureSpec(
        1,
        node=("type_onehot", "rel_pos", "normal", "hilum_dist", "wall_gap", "wall_dir", "q_node", "body",
              "e_ref", "e_col", "turn", "q0", "s_g", "nu", "phi"),
        edge=("rel", "length"),
        globals=("q0", "s_g", "e_ref", "e_col", "turn", "nu", "phi")),
    # 2 (2026-12-16): + the stiffness of eurelaps_lung's fraction model (the trees as a per-tet factor up to 100,
    # static.npz tet_scale) on the nodes and the edges, as logs (0 on the parenchyma and on every fast lung)
    2: FeatureSpec(
        2,
        node=("type_onehot", "rel_pos", "normal", "hilum_dist", "wall_gap", "wall_dir", "q_node", "body",
              "e_ref", "e_col", "turn", "q0", "s_g", "nu", "phi", "stiffness"),
        edge=("rel", "length", "stiffness"),
        globals=("q0", "s_g", "e_ref", "e_col", "turn", "nu", "phi")),
}


def get_spec(version):
    if version not in SPECS:
        raise ValueError("features.version %s unknown (available: %s)" % (version, sorted(SPECS)))
    return SPECS[version]


# ---- the load of a sample, as the FEM builds it ----
def load_terms(static, load):
    """(q_tri (T,) with NaN on clamped triangles, body magnitude, body direction (3,), L) of a sample: the
    FEM's LoadModel formulas (bit for bit: tests/test_features.py)."""
    from eurelaps_lung.config import released_direction
    from eurelaps_lung.fem.load import gravity_terms
    free = static.free_tri
    eA = released_direction(np.asarray(load.e_ref, float), np.asarray(load.e_col, float), load.turn)
    hn, L, bdir = gravity_terms(static.tri_centroid, static.tri_area, free, eA, np.asarray(load.e_col, float))
    q = np.where(free, load.lam * (load.q0 + load.s_g * hn), np.nan)
    has_body = bool(np.any(bdir != 0.0))
    return q, (load.lam * load.s_g if has_body else 0.0), bdir, L


def _q_node(static, q_tri):
    """Area-weighted mean of q over each node's free triangles (0 inside and on clamped nodes)."""
    n = static.n_nodes
    free = static.free_tri
    faces = static.faces.numpy()[free]
    w = np.repeat(static.tri_area[free], 3)
    num = np.zeros(n)
    den = np.zeros(n)
    np.add.at(num, faces.ravel(), w * np.repeat(q_tri[free], 3))
    np.add.at(den, faces.ravel(), w)
    return np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)


# ---- node features: (static, load, ctx) -> (n, d) ----
REL_SCALE = 100.0          # mm
HILUM_SCALE = 100.0        # mm
WALL_SCALE = 10.0          # mm
EDGE_SCALE = 10.0          # mm


def _bcast(static, v):
    return torch.as_tensor(np.asarray(v, float), dtype=torch.float32).reshape(1, -1).expand(static.n_nodes, -1)


NODE = {
    "type_onehot": lambda s, l, c: torch.nn.functional.one_hot(s.node_type, 3).float(),
    "rel_pos": lambda s, l, c: (s.pos - s.hilum_center) / REL_SCALE,
    "normal": lambda s, l, c: s.normal,
    "hilum_dist": lambda s, l, c: (s.hilum_dist / HILUM_SCALE)[:, None],
    "wall_gap": lambda s, l, c: (s.wall_gap / WALL_SCALE)[:, None],
    "wall_dir": lambda s, l, c: s.wall_dir,
    "q_node": lambda s, l, c: torch.as_tensor(c["q_node"], dtype=torch.float32)[:, None],
    "body": lambda s, l, c: _bcast(s, c["body"] * c["body_direction"] * c["L"]),   # dimensionless (x L)
    "e_ref": lambda s, l, c: _bcast(s, l.e_ref),
    "e_col": lambda s, l, c: _bcast(s, l.e_col),
    "turn": lambda s, l, c: _bcast(s, [1.0 if l.turn == "collapsing" else 0.0]),
    "q0": lambda s, l, c: _bcast(s, [l.lam * l.q0]),
    "s_g": lambda s, l, c: _bcast(s, [l.lam * l.s_g]),
    "nu": lambda s, l, c: _bcast(s, [l.nu]),
    "phi": lambda s, l, c: _bcast(s, [s.phi]),
    "stiffness": lambda s, l, c: s.node_log_stiffness[:, None],
}
NODE_DIMS = dict(type_onehot=3, rel_pos=3, normal=3, hilum_dist=1, wall_gap=1, wall_dir=3, q_node=1, body=3,
                 e_ref=3, e_col=3, turn=1, q0=1, s_g=1, nu=1, phi=1, stiffness=1)

EDGE = {
    "rel": lambda s, rel: rel / EDGE_SCALE,
    "length": lambda s, rel: rel.norm(dim=1, keepdim=True) / EDGE_SCALE,
    "stiffness": lambda s, rel: s.edge_log_stiffness[:, None],
}
EDGE_DIMS = dict(rel=3, length=1, stiffness=1)

GLOBAL = {
    "q0": lambda s, l: [l.lam * l.q0],
    "s_g": lambda s, l: [l.lam * l.s_g],
    "e_ref": lambda s, l: list(l.e_ref),
    "e_col": lambda s, l: list(l.e_col),
    "turn": lambda s, l: [1.0 if l.turn == "collapsing" else 0.0],
    "nu": lambda s, l: [l.nu],
    "phi": lambda s, l: [s.phi],
}
GLOBAL_DIMS = dict(q0=1, s_g=1, e_ref=3, e_col=3, turn=1, nu=1, phi=1)


def build(static, load, spec):
    """(x (n, C_node), edge_attr (E, C_edge), globals (C_glob,), GraphInfo without key / meta)."""
    q_tri, body, bdir, L = load_terms(static, load)
    ctx = dict(q_node=_q_node(static, q_tri), body=body, body_direction=bdir, L=L)
    x = torch.cat([NODE[k](static, load, ctx) for k in spec.node], dim=1)
    src, dst = static.edge_index
    rel = static.pos[dst] - static.pos[src]
    e = torch.cat([EDGE[k](static, rel) for k in spec.edge], dim=1)
    g = torch.tensor([v for k in spec.globals for v in GLOBAL[k](static, load)], dtype=torch.float32)
    info = GraphInfo(key=static.key, load=load, q_tri=torch.as_tensor(q_tri), body=float(body),
                     body_direction=torch.as_tensor(bdir))
    return x, e, g, info
