"""data/features.py against the FEM: the load per triangle and the body force equal eurelaps_lung's LoadModel
(bit for bit) for named positions, an arbitrary direction and both turns; shapes of the spec; the mirror."""

import numpy as np
import torch

import helpers

from eurelaps_gnn.data import features
from eurelaps_gnn.data.static import StaticStore
from eurelaps_gnn.types import Load

CASES = [("supine", "supine", "inflated"), ("supine", "left_lateral", "inflated"),
         ("supine", "left_lateral", "collapsing"), ("supine", "prone", "collapsing"),
         ("supine", [0.3, 0.8, -0.2], "inflated"), ("supine", [0.3, 0.8, -0.2], "collapsing")]


def _store():
    return StaticStore(helpers.prepared_lungs())


def test_load_equals_loadmodel():
    import json
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.fit import hilum_position
    from eurelaps_lung.fem.load import LoadModel
    store = _store()
    s = store.get("test_a")
    problem = store.problem("test_a")
    for ref, col, turn in CASES:
        E, q0, lam = 1100.0, 0.42, 0.7
        ov = ["physics.gravity=" + json.dumps(dict(reference=ref, collapse=col, turn=turn)), "physics.E_Pa=%r" % E,
              'physics.collapse={"q0": %r}' % q0]
        cfg = load_config(s.config_path, ov)
        model = LoadModel(cfg.physics, problem, hilum_position(cfg))
        level = model.forward_level()
        x = np.array([q0])
        g = cfg.physics.gravity
        load = Load(q0, model.slope_of_E(E), lam, g["reference"], g["collapse"], turn, 0.3)
        q, body, bdir, L = features.load_terms(s, load)
        qf = level.q_tri(x)
        free = ~np.isnan(qf)
        assert np.array_equal(np.isnan(q), ~free)
        assert np.array_equal(q[free], lam * qf[free]), np.abs(q[free] - lam * qf[free]).max()
        assert body == lam * level.body(x), (body, level.body(x))
        assert np.array_equal(bdir, model.body_direction) and L == model.extent
    return "%d cases bit for bit" % len(CASES)


def test_feature_shapes():
    store = _store()
    s = store.get("test_a")
    spec = features.get_spec(1)
    load = Load(0.5, 0.2, 1.0, (0, 1, 0), (1, 0, 0), "collapsing", 0.3)
    x, e, g, info = features.build(s, load, spec)
    assert x.shape == (s.n_nodes, spec.node_dim()) and e.shape == (s.edge_index.shape[1], spec.edge_dim())
    assert g.shape == (spec.global_dim(),) and torch.isfinite(x).all() and torch.isfinite(e).all()
    assert spec.node[:7] == ("type_onehot", "rel_pos", "normal", "hilum_dist", "wall_gap", "wall_dir", "q_node")
    qn = x[:, 14]                                       # after 3 + 3 + 3 + 1 + 1 + 3 channels
    assert float(qn[s.node_type == 0].abs().max()) == 0.0 and float(qn[s.node_type == 1].abs().min()) > 0
    return "%d node channels, %d edge, %d global" % (x.shape[1], e.shape[1], g.shape[0])


def test_mirror_is_a_solution():
    """A FEM frame mirrored (x -> -x) is an equilibrium of the mirrored problem: its residual equals the
    original one node by node (mirrored), both at the Newton tolerance."""
    from eurelaps_gnn.data.dataset import _run
    cache, lungs = helpers.cache_with_runs()
    store = StaticStore(lungs)
    e = [r for r in cache.runs("test_a", ("ok",)) if r.params.get("turn") == "collapsing"] or cache.runs("test_a", ("ok",))
    r = _run(e[0].path)
    k = len(r["lam"]) - 1
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    out = []
    for mirrored in (False, True):
        s = store.get("test_a", mirrored)
        load = Load(float(r["q0"]), float(r["s_g"]), float(r["lam"][k]), tuple(r["e_ref"]), tuple(r["e_col"]),
                    ("inflated", "collapsing")[int(r["turn"])], float(r["nu"]))
        U = torch.tensor(r["U"][k], dtype=torch.float64)
        if mirrored:
            load, U = load.mirrored(), U * flip
        q, body, bdir, _ = features.load_terms(s, load)
        res = store.residual(s.key, "cpu", torch.float64)
        parts = res.parts(U, q, load.nu, body, bdir)
        R = sum(parts.values())[res.free]
        out.append((R, parts["pressure"][res.free].norm(dim=1).mean()))
    (R0, p0), (R1, p1) = out
    assert torch.allclose(R1, R0 * flip, atol=1e-8 * float(p0)), float((R1 - R0 * flip).abs().max())
    rel = float(R0.norm(dim=1).mean() / p0)
    assert rel < 1e-5, rel
    return "residual / pressure force %.1e, mirrored = original" % rel


if __name__ == "__main__":
    helpers.run(globals())
