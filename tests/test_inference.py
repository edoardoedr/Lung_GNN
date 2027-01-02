"""Inference (eurelaps_gnn/inference): the PhysicsNeMo -> plain torch conversion against PhysicsNeMo's forward
(written out here from its 2.3.0 source), the static graph built in memory = prepare's static.npz, and the
prediction end to end on karl04 (a small model trained on the fixtures, exported, run as main_predict does, with
the FEM on the same arguments)."""

import json
import shutil

import numpy as np
import torch

import helpers
from helpers import TMP

from eurelaps_gnn.data.features import get_spec
from eurelaps_gnn.data.normalise import Normaliser


# ---- PhysicsNeMo MeshGraphNet, its forward as in v2.3.0 (meshgraphnet.py, gnn_layers/*), on a raw state dict ----
def _mlp(sd, prefix, x, layers, act, norm):
    for i in range(layers + 1):
        x = torch.nn.functional.linear(x, sd["%s.%d.weight" % (prefix, 2 * i)], sd["%s.%d.bias" % (prefix, 2 * i)])
        if i < layers:
            x = act(x)
    if norm:
        k = "%s.%d" % (prefix, 2 * layers + 1)
        x = torch.nn.functional.layer_norm(x, x.shape[-1:], sd[k + ".weight"], sd[k + ".bias"])
    return x


def _physicsnemo_forward(sd, x, e, edge_index, blocks, layers, act):
    src, dst = edge_index
    e = _mlp(sd, "edge_encoder.model", e, layers, act, True)
    v = _mlp(sd, "node_encoder.model", x, layers, act, True)
    for b in range(blocks):
        p = "processor.processor_layers.%d" % (2 * b)
        e = _mlp(sd, p + ".edge_mlp.model", torch.cat([e, v[src], v[dst]], 1), layers, act, True) + e
        agg = torch.zeros_like(v).index_add_(0, dst, e)
        p = "processor.processor_layers.%d" % (2 * b + 1)
        v = _mlp(sd, p + ".node_mlp.model", torch.cat([agg, v], 1), layers, act, True) + v    # [aggregated, node]
    return _mlp(sd, "node_decoder.model", v, layers, act, False)


def _random_physicsnemo_state(n_in, e_in, h, blocks, layers, gen):
    sd = {}

    def mlp(prefix, d_in, d_out, norm):
        d = d_in
        for i in range(layers + 1):
            o = d_out if i == layers else h
            sd["%s.%d.weight" % (prefix, 2 * i)] = torch.randn(o, d, generator=gen) / d ** 0.5
            sd["%s.%d.bias" % (prefix, 2 * i)] = torch.randn(o, generator=gen) * 0.1
            d = o
        if norm:
            sd["%s.%d.weight" % (prefix, 2 * layers + 1)] = 1 + 0.1 * torch.randn(d_out, generator=gen)
            sd["%s.%d.bias" % (prefix, 2 * layers + 1)] = 0.1 * torch.randn(d_out, generator=gen)
    mlp("edge_encoder.model", e_in, h, True)
    mlp("node_encoder.model", n_in, h, True)
    for b in range(blocks):
        mlp("processor.processor_layers.%d.edge_mlp.model" % (2 * b), 3 * h, h, True)
        mlp("processor.processor_layers.%d.node_mlp.model" % (2 * b + 1), 2 * h, h, True)
    mlp("node_decoder.model", h, 3, False)
    return sd


def test_physicsnemo_to_torch():
    """mgn_physicsnemo weights -> mgn_torch: the converted model computes PhysicsNeMo's forward (random weights,
    random graph, the normaliser keys carried; TE's _extra_state dropped)."""
    from eurelaps_gnn.inference.export import to_torch_model
    from eurelaps_gnn.models.base import build_model
    from eurelaps_gnn.types import Batch
    spec = get_spec(1)
    h, blocks, layers = 16, 3, 2
    gen = torch.Generator().manual_seed(0)
    sd = _random_physicsnemo_state(spec.node_dim(), spec.edge_dim(), h, blocks, layers, gen)
    norm = Normaliser.for_spec(spec)
    state = {"net." + k: v for k, v in sd.items()}
    state.update({"norm." + k: v for k, v in norm.state_dict().items()})
    state["net.node_encoder.model.5._extra_state"] = torch.zeros(0)
    desc = dict(type="mgn_physicsnemo", params=dict(hidden=h, blocks=blocks, mlp_layers=layers, activation="silu",
                                                    aggregation="sum"), spec=spec.to_dict())
    d2, w2 = to_torch_model(dict(model=desc, model_state=state))
    m = build_model(dict(type=d2["type"], params=d2["params"]), spec)
    m.load_state_dict(w2)
    n, E = 40, 160
    x = torch.randn(n, spec.node_dim(), generator=gen)
    ei = torch.randint(0, n, (2, E), generator=gen)
    ea = torch.randn(E, spec.edge_dim(), generator=gen)
    b = Batch(x=x, edge_attr=ea, edge_index=ei, graph=torch.zeros(n, dtype=torch.long), ptr=torch.tensor([0, n]),
              clamped=torch.zeros(n, dtype=torch.bool), free=torch.ones(n, dtype=torch.bool),
              surface=torch.zeros(n, dtype=torch.bool), globals=torch.zeros(1, spec.global_dim()), y=None, graphs=[],
              spec_id=spec.id)
    with torch.no_grad():
        ours = m.core(b, x, ea, None)
        ref = _physicsnemo_forward(sd, x, ea, ei, blocks, layers, torch.nn.functional.silu)
    d = float((ours - ref).abs().max())
    assert d < 1e-5, d
    assert d2["type"] == "mgn_torch" and not any(k.endswith("_extra_state") for k in w2)
    return "max difference %.1e" % d


def _transolver_case():
    """A small `transolver` checkpoint with large random weights (numpy's RandomState: the same everywhere), its
    temperatures on both sides of the clamp, and a batch of two graphs."""
    from eurelaps_gnn.models.base import build_model
    from eurelaps_gnn.types import Batch
    spec = get_spec(2)
    params = dict(hidden=16, blocks=3, heads=2, slices=8)
    rng = np.random.RandomState(0)
    draw = lambda *shape: torch.from_numpy(rng.standard_normal(shape).astype(np.float32))
    shapes = build_model(dict(type="transolver_torch", params=params), spec).state_dict()
    state = {k: 0.3 * draw(*v.shape) if k.startswith("net.") else v for k, v in sorted(shapes.items())}
    for i, t in enumerate(((0.1, 9.0), (1.0, 0.7), (3.0, 0.5))):
        state["net.blocks.%d.Attn.temperature" % i] = torch.tensor(t).reshape(1, 2, 1)[None]
    n = 70
    no = torch.zeros(n, dtype=torch.bool)
    b = Batch(x=draw(n, spec.node_dim()), edge_attr=torch.zeros(0, spec.edge_dim()),
              edge_index=torch.zeros(2, 0, dtype=torch.long), graph=(torch.arange(n) >= 40).long(),
              ptr=torch.tensor([0, 40, n]), clamped=no, free=~no, surface=no, globals=torch.zeros(2, spec.global_dim()),
              y=None, graphs=[None, None], pos=80 * draw(n, 3), spec_id=spec.id)
    desc = dict(type="transolver", params=dict(params, checkpoint_ratio=0.5), spec=spec.to_dict())
    return dict(model=desc, model_state=state), b


# PhysicsNeMo 2.3.0's own output on _transolver_case (Mac CPU, 2027-01-01): nodes 0, 39, 40, 69
TRANSOLVER_REF = [[0.7547, 0.08122, -0.05846], [0.29138, -0.24126, -0.92859], [0.62449, 0.00478, -0.50407],
                  [0.72084, 0.03014, -1.00869]]


def test_transolver_to_torch():
    """transolver (PhysicsNeMo) weights -> transolver_torch: PhysicsNeMo's output, recorded; where PhysicsNeMo is
    installed also the two models side by side, in both directions of the state dict (the same keys)."""
    from eurelaps_gnn.inference.export import to_torch_model
    from eurelaps_gnn.models.base import load_model
    state, b = _transolver_case()
    d2, w2 = to_torch_model(state)
    assert d2["type"] == "transolver_torch" and "checkpoint_ratio" not in d2["params"]
    m = load_model(dict(model=d2, model_state=w2)).eval()
    with torch.no_grad():
        ours = m(b)
    assert float(ours.std(0).min()) > 0.1                                # the nodes do differ
    d = float((ours[[0, 39, 40, 69]] - torch.tensor(TRANSOLVER_REF)).abs().max())
    assert d < 1e-4, d
    try:
        ref = load_model(state).eval()
    except ImportError:
        return "vs PhysicsNeMo's recorded output %.1e (PhysicsNeMo not installed)" % d
    with torch.no_grad():
        e = float((ours - ref(b)).abs().max())
    assert e < 1e-4 and set(ref.state_dict()) == set(m.state_dict()), e
    return "vs PhysicsNeMo's recorded output %.1e, side by side %.1e" % (d, e)


def test_static_in_memory():
    """inference.static_of (a new patient: no prepare) = prepare's static.npz of the same lung."""
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.problem import CollapseProblem
    from eurelaps_gnn.data.static import load_static
    from eurelaps_gnn.inference.surrogate import static_of
    lungs = helpers.prepared_lungs()
    cfg = load_config(lungs["test_a"] / "lung.json")
    s = static_of(cfg, CollapseProblem.load(cfg.setup_dir / "problem.npz"), "test_a")
    ref = load_static(lungs["test_a"])
    for k in ("pos", "edge_index", "node_type", "tets", "faces", "normal", "wall_gap", "wall_dir", "hilum_dist",
              "hilum_center", "area_node", "vol_node"):
        a, b = getattr(s, k), getattr(ref, k)
        assert a.shape == b.shape and torch.allclose(a.double(), b.double(), atol=1e-6), k
    assert s.phi == ref.phi and s.side == ref.side
    return "%d nodes, phi %.3f, side %s" % (s.n_nodes, s.phi, s.side)


_RUN = []


def _trained_run():
    """A small model trained on the fixtures (test_train's settings, data only), once per process."""
    if not _RUN:
        import test_train
        from eurelaps_gnn import training
        cfg = test_train._cfg("smoke_predict")
        cfg.loss = dict(terms=[dict(type="data_mse", weight=1.0)])
        training.run(cfg, cfg.run_dir)
        _RUN.append(cfg.run_dir)
    return _RUN[0]


def test_evaluate():
    """main_evaluate on the fixtures' cache: refused while the test lungs are the run's training lungs, then with
    allow_training_patients; frames.csv, summary.json (groups, hilum bins), the comparison table."""
    helpers.need_case()
    from eurelaps_gnn.config import EvaluateConfig, load
    from eurelaps_gnn.evaluation.run import run
    cache, lungs = helpers.cache_with_runs()
    run_dir = _trained_run()
    raw = dict(runs=[str(run_dir)], name="fixtures", output_dir=str(TMP / "eval"),
               lungs=[str(lungs["test_a"]), str(lungs["test_b"])], groups={"A": ["test_a"], "B": ["test_b*"]},
               cache=dict(dir=str(helpers.CACHE), generation=helpers.GEN_NAME), generate=str(TMP / "generate_test.json"),
               device="cpu", loader_workers=0, batch_graphs=4)
    cfg, _, _ = load(EvaluateConfig, raw, base_dir=TMP)
    try:
        run(cfg)
        raise AssertionError("evaluated on the run's training lungs")
    except ValueError as e:
        assert "trained on test lungs" in str(e), e
    cfg.allow_training_patients = True
    res = run(cfg)
    s = res[run_dir.name]
    n = 2 * helpers.N_RUNS * helpers.GEN["frames"]
    assert s["frames"] == n and set(s["groups"]) == {"A", "B"} and s["groups"]["A"]["frames"] == n // 2, s["groups"]
    assert s["hilum_distance"] and sum(b["nodes"] for b in s["hilum_distance"]) > 0
    assert (run_dir / "eval/fixtures/frames.csv").is_file() and (TMP / "eval/fixtures/comparison.csv").is_file()
    o = s["overall"]
    assert np.isfinite(o["err_mean"]) and "admissibility_tets_inverted_mean" in o
    return "%d frames, mean %.2f mm, %d hilum bins" % (s["frames"], o["err_mean"], len(s["hilum_distance"]))


def test_evaluate_split():
    """main_evaluate against "split": the run on its own validation frames (its lungs, cache, generation), the
    same frames as scripts/eval_frames.py; then split train."""
    helpers.need_case()
    from eurelaps_gnn.config import EvaluateConfig, load
    from eurelaps_gnn.evaluation.run import run
    from eurelaps_gnn.evaluation.split import split_frames, train_config
    run_dir = _trained_run()
    raw = dict(against="split", runs=[str(run_dir)], name="val_fixture", output_dir=str(TMP / "eval"),
               device="cpu", loader_workers=0, batch_graphs=4)
    cfg, _, _ = load(EvaluateConfig, raw, base_dir=TMP)
    s = run(cfg)[run_dir.name]
    split = json.loads((run_dir / "split.json").read_text())
    _, _, _, items, ids = split_frames(train_config(run_dir), run_dir, "val")
    assert ids == split["val"] and s["frames"] == len(items) > 0 and s["split_lungs"] == len(ids), s
    assert not s["training_lungs_evaluated"] and "-" not in s["groups"], s["groups"]     # no groups: per dataset
    assert (run_dir / "eval/val_fixture/frames.csv").is_file() and (TMP / "eval/val_fixture/comparison.csv").is_file()
    assert s["frames_generation"] == helpers.GEN_NAME
    from eurelaps_gnn.data import manifest                      # the run on another run's (here fewer) frames
    m = manifest.read(run_dir / "frames.json")
    f = TMP / "frames_one.json"
    f.write_text(json.dumps(dict(m, val={l: r[:1] for l, r in m["val"].items()})))
    cfg.frames, cfg.name = str(f), "val_frames_fixture"
    one = run(cfg)[run_dir.name]
    assert one["frames"] == helpers.GEN["frames"] and one["frames_signature"] != s["frames_signature"], one
    cfg.frames = None
    cfg.split, cfg.name, cfg.max_frames = "train", "train_fixture", 5
    t = run(cfg)[run_dir.name]
    assert t["frames"] == 5 and t["frames_signature"] != s["frames_signature"], t
    return "val %d frames (%d lungs) %.2f mm, train %.2f mm" % (s["frames"], len(ids), s["overall"]["err_mean"],
                                                                 t["overall"]["err_mean"])


def _patient(out):
    """test_a's eurelaps_lung config writing into `out`: karl04's setup copied (a prediction may rebuild it: never
    through a link into the case, 2026-12-15), its input surfaces, CT values and hilum linked (read only)."""
    lungs = helpers.prepared_lungs()
    raw = json.loads((lungs["test_a"] / "lung.json").read_text())
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copytree(helpers.CASE / "fem" / "setup", out / "fem" / "setup")
    for f in helpers.CASE.iterdir():
        if f.name not in ("runs", "logs", "checks", "fem"):
            (out / f.name).symlink_to(f)
    raw.update(output_dir=str(out), run_name="predict")
    return raw


def _check_publishable(path, rec, run_dir):
    """The model file: weights_only, no folder and no lung in it, its sha256; an unsafe file refused, a checkpoint in
    its run folder still loaded."""
    import hashlib
    import pathlib
    from eurelaps_gnn.inference.export import plain, public_source
    from eurelaps_gnn.inference.surrogate import Surrogate

    def strings(v):
        if isinstance(v, dict):
            return [s for k, x in v.items() for s in strings(k) + strings(x)]
        return [s for x in v for s in strings(x)] if isinstance(v, (list, tuple)) else [v] if isinstance(v, str) else []
    st = torch.load(path, weights_only=True)
    assert not [s for s in strings(st) if "/" in s or "\\" in s], strings(st)
    assert st["source"]["run"] == run_dir.name and rec["run"] == str(run_dir)
    assert rec["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    pub = public_source(dict(rec, check=dict(lung="/data/patient_x", loads=4, max_difference_mm=0.0)))
    assert pub["check"] == dict(loads=4, max_difference_mm=0.0) and "patient_x" not in str(pub)
    assert plain(dict(a=np.float64(2), b=(np.int64(1), torch.__version__)))["b"] == [1, str(torch.__version__)]

    bad = TMP / "unsafe_model.pt"
    torch.save(dict(st, extra=pathlib.PurePosixPath("x")), bad)
    try:
        Surrogate.load(bad, device="cpu")
        raise AssertionError("a file with other objects was loaded")
    except ValueError as e:
        assert "could run code" in str(e)
    finally:
        bad.unlink()
    assert Surrogate.load(run_dir, device="cpu").ranges is not None
    Surrogate.load(run_dir / "checkpoints" / "best.pt", device="cpu")


def test_predict_end_to_end():
    """export -> main_predict's run on a config: p0 given (the collapse % is the result), then that collapse % asked
    (the q0 search finds the same q0), with the sequence for Slicer, the prediction only (no FEM)."""
    helpers.need_case()
    from eurelaps_gnn.inference import export
    from eurelaps_gnn.inference.predict import run
    from eurelaps_gnn.inference.surrogate import Surrogate
    run_dir = _trained_run()
    path, rec = export.export(run_dir)
    st = torch.load(path, weights_only=False)
    assert st["format"] == "eurelaps_gnn.model" and st["model"]["type"] == "mgn_torch"
    r = st["ranges"]
    assert r["q0"] == [0.1, 1.5] and r["s_g"] is not None and r["phi"] is not None and r["frames"] == 3, r
    sur = Surrogate.load(path, device="cpu")
    _check_publishable(path, rec, run_dir)

    assert r["mesh_size_mm"] == 10.0, r["mesh_size_mm"]
    out = TMP / "predict_case"
    cfg = _patient(out)
    assert cfg["fem_setup"]["mesh_size_mm"] == 3.5                  # karl04's config: the 3.5 mm campaign
    stamp = (out / "fem/setup/problem.npz").stat().st_mtime_ns
    s1 = run(cfg, sur, p0=300.0, E=1300.0, frames=2, run_name="gnn_p0")
    assert (out / "fem/setup/problem.npz").stat().st_mtime_ns == stamp, "the 10 mm setup was rebuilt"
    d = out / "runs/gnn_p0"
    for f in ("surface.vtp", "state.npz", "summary.json", "sequence/frame_002.vtp", "sequence/collapse.pvd",
              "sequence/load_collapse_in_slicer.py"):
        assert (d / f).is_file(), f
    assert s1["forward_model"] == "surrogate" and s1["prediction"]["driven_by"] == "p0"
    assert abs(s1["physics"]["q0"] - 300.0 / 1300.0) < 1e-9 and "compression" in s1
    assert "vs_fem" not in s1 and not (out / "runs/gnn_p0_fem").exists()       # only the prediction
    assert np.isfinite(s1["assd_mm"])           # karl04 has its real collapsed lung: eurelaps_lung's target errors

    # the q0 search (eurelaps_lung's find_q0) through the surrogate: an analytic one, a uniform shrink about the
    # centroid with V / V0 = 1 - 0.6 q0 (the small trained model's volume is not monotonic in q0)
    class Shrink(Surrogate):
        def predict(self, static, loads):
            c = static.pos.double().mean(0)
            out = []
            for l in loads:
                f = (1.0 - 0.6 * l.lam * l.q0) ** (1.0 / 3.0)
                out.append(((f - 1.0) * (static.pos.double() - c)).numpy())
            self.passes += len(loads)
            return out
    s2 = run(cfg, Shrink(sur.model, sur.ranges, device="cpu"), collapse=30.0, frames=0, run_name="gnn_c", E=1300.0)
    assert abs(s2["collapse_percent"] - 30.0) <= 100 * 0.005 and abs(s2["physics"]["q0"] - 0.5) < 0.01, s2["physics"]
    assert s2["prediction"]["driven_by"] == "collapse" and s2["volume_search"]["history"]
    # rebuild=False (the evaluation): a lung without its setup is an error, not a new setup
    from eurelaps_gnn.inference.predict import setup_change
    empty = TMP / "predict_empty"
    shutil.rmtree(empty, ignore_errors=True)
    assert "problem.npz" in setup_change(dict(cfg, output_dir=str(empty)), [])
    return ("p0 300 Pa: collapse %.1f %% (tiny model), ASSD to the real lung %.1f mm; 30 %% asked (analytic "
            "surrogate) -> %.2f %%, q0 %.4f (exact 0.5) in %d passes" % (
                s1["collapse_percent"], s1["assd_mm"], s2["collapse_percent"], s2["physics"]["q0"], s2["solves"]))


def test_evaluate_real():
    """main_evaluate against "real": a test lung (karl04 again, its setup copied) predicted at the load of a fit run
    (from_fit, q0 given), compared with its real collapsed lung; the FEM run's errors beside."""
    helpers.need_case()
    from eurelaps_gnn.config import EvaluateConfig, load
    from eurelaps_gnn.evaluation.run import run
    lungs = helpers.prepared_lungs()
    run_dir = _trained_run()
    folder = TMP / "lungs_real" / "test_r"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(lungs["test_a"], folder)
    out = TMP / "predict_real"
    raw = _patient(out)
    (folder / "lung.json").write_text(json.dumps(raw))
    fit = out / "runs" / "fake_fit"
    fit.mkdir(parents=True)
    (fit / "summary.json").write_text(json.dumps(dict(
        physics=dict(E_Pa=1300.0, nu=0.3, tissue_density_kg_m3=200.0, q0=0.3), assd_mm=4.2, mean_err_mm=5.1,
        p95_err_mm=12.0, collapse_percent=50.0)))
    cfg, _, _ = load(EvaluateConfig, dict(
        against="real", runs=[str(run_dir)], name="real_fixture", output_dir=str(TMP / "eval"),
        lungs=[str(folder)], groups={"HD": ["test_*"]}, device="cpu", allow_training_patients=True,
        real=dict(collapse=None, from_fit="fake_fit", fem_runs=["fake_fit"])), base_dir=TMP)
    s = run(cfg)[run_dir.name]
    o = s["overall"]
    assert o["lungs"] == 1 and o["failed"] == 0 and np.isfinite(o["assd_mm"]) and o["fake_fit_assd_mm"] == 4.2, o
    assert (out / "runs" / ("gnn_real_fixture_%s" % run_dir.name) / "summary.json").is_file()
    assert (run_dir / "eval/real_fixture/real.csv").is_file() and set(s["groups"]) == {"HD"}
    return "ASSD %.1f mm (tiny model) beside the FEM run's 4.2" % o["assd_mm"]


if __name__ == "__main__":
    helpers.run(globals())
