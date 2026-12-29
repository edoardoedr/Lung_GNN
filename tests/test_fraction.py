"""eurelaps_lung's fraction model (airways, arteries, veins as a stiffness factor per tet, x100: its
predict.MODEL_PRESETS "fraction") in the GNN: the models accepted, the dataset overrides, karl04 prepared with
it (on its 10 mm campaign-v3 setup: the fraction model uses the standard mesh, so the logic is the 3.5 mm one on a
graph the Mac solves quickly), static.npz version 2 (tet_scale and the stiffness features), features v2, and the
residual of the mirrored lung with the original's factors. Kept in tests/.tmp/lungs_fraction.

    /opt/miniconda3/envs/lungfem/bin/python tests/test_fraction.py
"""

import json

import numpy as np
import torch

import helpers
from helpers import LC, LUNG_OVERRIDES, TMP, Skip

FOLDER = TMP / "lungs_fraction" / "test_frac"
KARL04 = LC / "configs/karl04.json"


def _trees():
    return json.loads(KARL04.read_text())["inputs"]["structures"]


def need_trees():
    helpers.need_case()
    if not all((helpers.DATA / f).is_file() for f in _trees().values()):
        raise Skip("no karl04 trees in %s" % helpers.DATA)


def fraction_lung():
    """karl04 prepared with the fraction model (once), on its 10 mm setup."""
    need_trees()
    from eurelaps_gnn import prepare
    if not (FOLDER / "static.npz").is_file():
        ov = prepare.model_overrides("fraction", _trees()) + LUNG_OVERRIDES + ["fem_setup.mesh_size_mm=10.0"]
        prepare.prepare_lung(KARL04, ov, FOLDER, dict(lung_id="test_frac", patient_id="test/frac", dataset="test"))
    return FOLDER


def test_models_and_overrides():
    """fast and fraction are covered, conforming is refused; the dataset key model gives eurelaps_lung's preset
    (trees as inputs, x100, representation fraction, 3.5 mm) before the dataset's own overrides."""
    from eurelaps_lung.config import load_config
    from eurelaps_gnn.config import DatasetConfig, build
    from eurelaps_gnn.data.static import model_of, require_supported
    from eurelaps_gnn.prepare import model_overrides
    need_trees()
    base = ["data_dir=%s" % helpers.DATA, "output_dir=%s" % (TMP / "fraction_cfg")]
    assert model_overrides("fast", _trees()) == []
    ov = model_overrides("fraction", _trees())
    assert "fem_setup.mesh_size_mm=3.5" in ov and "fem_setup.structures.representation=fraction" in ov
    assert sum(o.startswith("inputs.") for o in ov) == 3
    cfg = load_config(KARL04, ov + base)
    assert model_of(require_supported(cfg, "f")) == "fraction" and cfg.fem_setup.mesh_size_mm == 3.5
    assert model_of(require_supported(load_config(KARL04, base), "fast")) == "fast"
    conf = load_config(KARL04, base + ['inputs.airways="lung_airways.vtk"',
                                       'physics.materials.airways={"E_ratio": 5.0, "nu": 0.3}',
                                       'fem_setup.structures={"representation": "conforming"}'])
    try:
        require_supported(conf, "conforming")
        raise AssertionError("conforming accepted")
    except ValueError as e:
        assert "fast and fraction models only" in str(e)
    try:
        model_overrides("fraction", {"airways": "a.vtk"})
        raise AssertionError("fraction without the three trees accepted")
    except ValueError as e:
        assert "arteries" in str(e)
    try:
        build(DatasetConfig, dict(name="x", model="conforming"), "d")
        raise AssertionError("dataset model conforming accepted")
    except ValueError:
        pass
    return "%d overrides of the preset" % len(ov)


def test_static_v2():
    """static.npz of a fraction lung: tet_scale = eurelaps_lung's factors (1..100), the node / edge stiffness the
    logs of their means (0 away from the trees), the report says the model; a version-1 file loads as fast."""
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.problem import CollapseProblem
    from eurelaps_gnn.data.static import load_static, static_from_arrays, tet_scale_of
    folder = fraction_lung()
    s = load_static(folder)
    rep = json.loads((folder / "prepare_report.json").read_text())
    assert s.model == "fraction" and rep["model"] == "fraction" and rep["static_version"] == 2
    cfg = load_config(folder / "lung.json")
    expected = tet_scale_of(cfg, CollapseProblem.load(cfg.setup_dir / "problem.npz"))
    assert np.allclose(s.tet_scale.numpy(), expected, rtol=1e-6)
    sc = s.tet_scale.numpy()
    assert sc.min() >= 1.0 and 50 < sc.max() <= 100.0 + 1e-4 and (sc > 1).sum() == rep["stiffened_tets"] > 0
    ns, es = s.node_log_stiffness.numpy(), s.edge_log_stiffness.numpy()
    assert ns.min() >= -1e-6 and es.min() >= -1e-6 and ns.max() > 1.0 and es.max() > 1.0
    assert ns.max() <= np.log(100) + 1e-4 and (ns == 0).sum() > 0
    with np.load(folder / "static.npz") as d:
        a = {k: d[k] for k in d.files if k not in ("tet_scale", "node_log_stiffness", "edge_log_stiffness")}
    info = json.loads(str(a["info"]))
    info.pop("model")
    a["info"] = np.array(json.dumps(info))
    old = static_from_arrays(a, folder)
    assert old.model == "fast" and float(old.tet_scale.min()) == 1.0 == float(old.tet_scale.max())
    assert float(old.node_log_stiffness.abs().max()) == 0.0 == float(old.edge_log_stiffness.abs().max())
    return "%d of %d tets stiffened (max x%.0f), node log-stiffness up to %.2f" % (
        rep["stiffened_tets"], len(sc), sc.max(), ns.max())


def test_features_v2():
    """spec v2 = v1 + the stiffness on nodes and edges; mirrored, the stiffness is the same (a per-tet factor)."""
    from eurelaps_gnn.data import features
    from eurelaps_gnn.data.static import StaticStore
    from eurelaps_gnn.types import Load
    store = StaticStore({"test_frac": fraction_lung()})
    v1, v2 = features.get_spec(1), features.get_spec(2)
    assert v2.node_dim() == v1.node_dim() + 1 and v2.edge_dim() == v1.edge_dim() + 1
    load = Load(0.5, 0.1, 1.0, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), "inflated", 0.3)
    x, e, _, _ = features.build(store.get("test_frac"), load, v2)
    xm, em, _, _ = features.build(store.get("test_frac", True), load.mirrored(), v2)
    s = store.get("test_frac")
    assert torch.equal(x[:, -1], s.node_log_stiffness) and torch.equal(e[:, -1], s.edge_log_stiffness)
    assert torch.equal(x[:, -1], xm[:, -1]) and torch.equal(e[:, -1], em[:, -1])
    return "node %d -> %d channels, edge %d -> %d" % (v1.node_dim(), v2.node_dim(), v1.edge_dim(), v2.edge_dim())


def test_residual_with_trees_and_mirror():
    """The residual of the fraction lung = eurelaps_lung's from the trees' surfaces (given factors = computed),
    differs from the fast one, and mirrored it is the original mirrored node by node (eurelaps_lung would put the
    trees' factors on the wrong tets of a mirrored mesh: the store gives the original's)."""
    from eurelaps_lung.fem.torch_physics import CollapseResidual
    from eurelaps_gnn.data import features
    from eurelaps_gnn.data.static import StaticStore
    from eurelaps_gnn.types import Load
    store = StaticStore({"test_frac": fraction_lung()})
    s = store.get("test_frac")
    load = Load(0.6, 0.15, 1.0, (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), "inflated", 0.3)
    U = torch.as_tensor(np.random.default_rng(0).normal(scale=0.3, size=(s.n_nodes, 3)))
    q, body, bdir, _ = features.load_terms(s, load)
    res = store.residual(s.key, "cpu", torch.float64)
    R = res.residual(U, q, load.nu, body, bdir)
    own = CollapseResidual.from_config(store.eurelaps_config("test_frac"), store.problem("test_frac"), s.sign,
                                       "cpu", torch.float64)
    assert torch.allclose(own.residual(U, q, load.nu, body, bdir), R, rtol=1e-5, atol=1e-9 * float(R.abs().max()))
    fast = CollapseResidual(store.problem("test_frac"), dict(res.options, structure_fraction=None), s.sign)
    Rf = fast.residual(U, q, load.nu, body, bdir)
    assert float((Rf - R).abs().max()) > 0.1 * float(R.abs().max())
    flip = torch.tensor([-1.0, 1.0, 1.0], dtype=torch.float64)
    sm = store.get("test_frac", True)
    lm = load.mirrored()
    qm, bm, dm, _ = features.load_terms(sm, lm)
    Rm = store.residual(sm.key, "cpu", torch.float64).residual(U * flip, qm, lm.nu, bm, dm)
    err = float((Rm - R * flip).abs().max()) / float(R.abs().max())
    assert err < 1e-9, err
    return "trees change R by %.0f %% of its max; mirrored vs original %.0e" % (
        100 * float((Rf - R).abs().max()) / float(R.abs().max()), err)


def test_predict_fraction():
    """main_predict's run on a fraction lung (the evaluation against the real lungs of a fraction surrogate): the
    model is the lung config's own (fraction, passed to eurelaps_lung's configure), the static in memory carries the
    trees' factors (= static.npz's), the setup is used as it is (rebuild=False); a surrogate without the stiffness
    features is refused on it. An analytic surrogate (a uniform shrink): the plumbing, not the accuracy."""
    import shutil
    from eurelaps_gnn.data.features import get_spec
    from eurelaps_gnn.data.static import load_static
    from eurelaps_gnn.inference.predict import lung_model, run
    from eurelaps_gnn.inference.surrogate import Surrogate
    from eurelaps_gnn.models.base import build_model
    folder = fraction_lung()
    raw = json.loads((folder / "lung.json").read_text())
    out = TMP / "predict_fraction"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copytree(helpers.CASE / "fem" / "setup", out / "fem" / "setup")     # never a link into the case
    for f in helpers.CASE.iterdir():
        if f.name not in ("runs", "logs", "checks", "fem"):
            (out / f.name).symlink_to(f)
    raw.update(output_dir=str(out), run_name="predict")
    assert lung_model(raw) == "fraction"
    seen = []

    class Shrink(Surrogate):
        def predict(self, static, loads):
            seen.append(static)
            c = static.pos.double().mean(0)
            res = [((1.0 - 0.6 * l.lam * l.q0) ** (1.0 / 3.0) - 1.0) * (static.pos.double() - c) for l in loads]
            self.passes += len(loads)
            return [r.numpy() for r in res]

        def check(self, load, static):
            return []

    def surrogate(version):
        m = build_model(dict(type="mgn_torch", params=dict(hidden=8, blocks=1)), get_spec(version))
        return Shrink(m, dict(mesh_size_mm=10.0), device="cpu")

    try:
        run(raw, surrogate(1), p0=300.0, E=1300.0, frames=0, run_name="gnn_v1", rebuild=False)
        raise AssertionError("a surrogate without stiffness features accepted on a fraction lung")
    except ValueError as e:
        assert "stiffness" in str(e), e
    stamp = (out / "fem/setup/problem.npz").stat().st_mtime_ns
    s = run(raw, surrogate(2), p0=300.0, E=1300.0, frames=0, run_name="gnn_frac", rebuild=False)
    assert (out / "fem/setup/problem.npz").stat().st_mtime_ns == stamp, "the setup was rebuilt"
    assert s["prediction"]["model"] == "fraction" and s["forward_model"] == "surrogate", s["prediction"]
    assert (out / "runs/gnn_frac/summary.json").is_file() and np.isfinite(s["collapse_percent"])
    ref = load_static(folder)
    got = np.asarray(seen[-1].node_log_stiffness, float).ravel()
    assert np.abs(got - np.asarray(ref.node_log_stiffness, float).ravel()).max() < 1e-6 and got.max() > 1.0
    return "fraction predicted (collapse %.1f %%, analytic surrogate), node stiffness = static.npz's (max %.2f)" % (
        s["collapse_percent"], got.max())


if __name__ == "__main__":
    helpers.run(globals())
