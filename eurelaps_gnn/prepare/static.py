"""static.npz: the per-lung graph and geometry the network and the features need (GNN_PLAN.md 5.1), built
once from the eurelaps_lung setup (problem.npz). numpy only (readable without torch)."""

import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

STATIC_VERSION = 2          # 2 (2026-12-16): tet_scale and the stiffness features (the fraction model)
TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def tet_edges(tets):
    """(2, E) unique edges of the tets, both directions, sorted."""
    e = np.concatenate([tets[:, [a, b]] for a, b in TET_EDGES])
    e = np.unique(np.sort(e, axis=1), axis=0)
    both = np.concatenate([e, e[:, ::-1]])
    order = np.lexsort((both[:, 1], both[:, 0]))
    return both[order].T.astype(np.int64)


def node_types(n, surface_nodes, faces, clamped_tri):
    t = np.zeros(n, np.int8)
    t[surface_nodes] = 1
    t[np.unique(faces[clamped_tri])] = 2
    return t


def hilum_distance(pos, edge_index, clamped_nodes):
    """Shortest path length along the mesh edges to the nearest clamped node (mm)."""
    src, dst = edge_index
    w = np.linalg.norm(pos[src] - pos[dst], axis=1)
    G = coo_matrix((w, (src, dst)), shape=(len(pos), len(pos))).tocsr()
    d = dijkstra(G, directed=False, indices=clamped_nodes, min_only=True)
    return np.where(np.isfinite(d), d, d[np.isfinite(d)].max())


def lung_side(pos, hilum_center):
    """left | right from the geometry: the hilum is medial, x points to the patient's left in LPS, so a left
    lung lies at larger x than its hilum."""
    return "left" if pos[:, 0].mean() > hilum_center[0] else "right"


def stiffness(tets, vol, edge_index, scale, n):
    """(node_log_stiffness (n,), edge_log_stiffness (E,)) of a stiffness factor per tet: the log of its volume-
    weighted mean over the tets around each node, and of its mean over the tets holding each edge (both 0 where
    the factor is 1: the fast model)."""
    scale = np.asarray(scale, float)
    num, den = np.zeros(n), np.zeros(n)
    np.add.at(num, tets.ravel(), np.repeat(vol * scale, 4))
    np.add.at(den, tets.ravel(), np.repeat(vol, 4))
    node = np.log(num / np.maximum(den, 1e-30))
    pairs = np.sort(np.concatenate([tets[:, [a, b]] for a, b in TET_EDGES]), axis=1)
    keys = pairs[:, 0] * n + pairs[:, 1]
    uniq, inv = np.unique(keys, return_inverse=True)
    s_sum = np.bincount(inv, weights=np.tile(scale, len(TET_EDGES)), minlength=len(uniq))
    count = np.bincount(inv, minlength=len(uniq))
    src, dst = edge_index
    k = np.searchsorted(uniq, np.minimum(src, dst) * n + np.maximum(src, dst))
    if np.any(uniq[k] != np.minimum(src, dst) * n + np.maximum(src, dst)):
        raise ValueError("edge_index: an edge of no tet")
    return node, np.log(s_sum[k] / count[k])


def build_static(cfg, problem, phi, sign, meta, tet_scale=None):
    """The arrays of static.npz. cfg: eurelaps_lung PipelineConfig; problem: CollapseProblem; phi: the
    barrier's phi (0 without barrier); sign: the torch core's sign_check; meta: lung_id, patient_id, dataset,
    scanner, side (None: from the geometry); tet_scale: the stiffness factor per tet of the lung's model
    (data/static.tet_scale_of; None: ones, the fast model)."""
    from eurelaps_lung.fem.fit import hilum_position
    from eurelaps_lung.fem.geometry import tri_geometry, vertex_normals

    pos = np.asarray(problem.nodes, float)
    tets = np.asarray(problem.tets, np.int64)
    surf = np.asarray(problem.surface_nodes, np.int64)
    tris = np.asarray(problem.tris, np.int64)
    faces = surf[tris]
    clamped = np.asarray(problem.clamped_tri, bool)
    n = len(pos)
    edge_index = tet_edges(tets)
    ntype = node_types(n, surf, faces, clamped)

    Xs = pos[surf]
    normal = np.zeros((n, 3))
    normal[surf] = vertex_normals(Xs, tris)
    C, _, area = tri_geometry(Xs, tris)
    area_node = np.zeros(n)
    np.add.at(area_node, faces[~clamped].ravel(), np.repeat(area[~clamped] / 3.0, 3))
    vol = np.linalg.det(np.stack([pos[tets[:, k]] - pos[tets[:, 0]] for k in (1, 2, 3)], axis=2)) / 6.0
    if np.any(vol <= 0):
        raise ValueError("problem.npz: %d tets with non-positive volume" % int((vol <= 0).sum()))
    vol_node = np.zeros(n)
    np.add.at(vol_node, tets.ravel(), np.repeat(vol / 4.0, 4))

    wall_gap, wall_dir = np.zeros(n), np.zeros((n, 3))
    if problem.has_wall_field:
        wf = problem.wall_field()
        if not np.all(wf.inside(Xs)):
            raise ValueError("wall field: reference surface points outside the grid")
        ph, g = wf(Xs, derivatives=1)
        wall_gap[surf] = ph - np.asarray(problem.wall_field_allow, float)
        wall_dir[surf] = g

    clamped_nodes = np.flatnonzero(ntype == 2)
    if len(clamped_nodes) == 0:
        raise ValueError("no clamped node: the hilum clamp is missing")
    hdist = hilum_distance(pos, edge_index, clamped_nodes)
    hc = hilum_position(cfg)
    hilum_center = np.asarray(hc, float) if hc is not None else pos[clamped_nodes].mean(axis=0)
    side = meta.get("side") or lung_side(pos, hilum_center)
    if side not in ("left", "right"):
        raise ValueError("side: left | right")
    from ..data.static import model_of
    scale = np.ones(len(tets)) if tet_scale is None else np.asarray(tet_scale, float)
    if scale.shape != (len(tets),) or not np.all(np.isfinite(scale)) or np.any(scale < 1.0 - 1e-9):
        raise ValueError("tet_scale: one factor >= 1 per tet")
    node_st, edge_st = stiffness(tets, vol, edge_index, scale, n)
    info = dict(lung_id=meta["lung_id"], patient_id=meta["patient_id"], dataset=meta["dataset"],
                scanner=meta.get("scanner"), side=side, phi=float(phi), sign=float(sign),
                static_version=STATIC_VERSION, model=model_of(cfg))
    return dict(pos=pos, edge_index=edge_index, node_type=ntype, tets=tets, faces=faces, tris=tris,
                surf_node=surf, clamped_tri=clamped, normal=normal, area_node=area_node, vol_node=vol_node,
                wall_gap=wall_gap, wall_dir=wall_dir, hilum_dist=hdist, hilum_center=hilum_center,
                tri_centroid=C, tri_area=area, tet_scale=scale.astype(np.float32),
                node_log_stiffness=node_st.astype(np.float32), edge_log_stiffness=edge_st.astype(np.float32),
                info=np.array(json.dumps(info)))


def write_static(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return path
