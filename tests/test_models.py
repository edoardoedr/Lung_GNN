"""Contract of every registered model (GNN_PLAN.md 15.4): output shape, hard clamp exactly zero, finite
gradients, save -> load gives the same output, a batch of another feature spec is refused; graphs of different
sizes in one batch (as one by one, nothing passes between them), node permutations, the load and the stiffness
reaching the output, the losses on its predictions, the prediction = the training's batches. A model whose optional
library is missing (PhysicsNeMo on the Mac) or that is not written yet is reported, not failed: "not run" is not a
test passed (run this file on the server too). The wrappers of such libraries are also run on a small stand-in with
the library's signature (their own logic only)."""

import copy
import io
import sys
import types

import torch

import helpers

from eurelaps_gnn.data import features
from eurelaps_gnn.data.dataset import Collate, GraphDataset
from eurelaps_gnn.data.normalise import Normaliser
from eurelaps_gnn.data.static import StaticStore
from eurelaps_gnn.models import build_model, load_model
from eurelaps_gnn.models.ragged import per_graph
from eurelaps_gnn.registry import LOSSES, MODELS
from eurelaps_gnn.training import checkpoint

SMALL = dict(hidden=16, blocks=2, heads=2, slices=8, modes=[4, 4, 4], in_mlp=[16], out_mlp=[16])


# ---- stand-ins for PhysicsNeMo's Transolver and GeoTransolver, only where PhysicsNeMo is missing ----
class _StandIn(torch.nn.Module):
    """The arguments of physicsnemo 2.3.0's Transolver (another one is a TypeError), a much simpler network."""

    def __init__(self, functional_dim, out_dim, embedding_dim=None, n_layers=4, n_hidden=256, dropout=0.0, n_head=8,
                 act="gelu", mlp_ratio=4, slice_num=32, unified_pos=False, ref=8, structured_shape=None, use_te=True,
                 time_input=False, plus=False, activation_checkpointing=False, checkpointing_ratio=1.0):
        super().__init__()
        assert not use_te and isinstance(activation_checkpointing, bool) and structured_shape is None
        self.a = torch.nn.Linear(functional_dim + embedding_dim, n_hidden)
        self.b = torch.nn.Linear(2 * n_hidden, out_dim)

    def forward(self, fx, embedding=None, time=None):
        assert fx.ndim == 3 and embedding.shape == (*fx.shape[:2], 3) and time is None
        h = torch.tanh(self.a(torch.cat((embedding, fx), -1)))
        return self.b(torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1))


class _GeoStandIn(torch.nn.Module):
    """The arguments of physicsnemo 2.3.0's GeoTransolver, a much simpler network: the geometry pooled over the
    nodes and the global token reach every node (as its context does)."""

    def __init__(self, functional_dim, out_dim, geometry_dim=None, global_dim=None, n_layers=4, n_hidden=256,
                 dropout=0.0, n_head=8, act="gelu", mlp_ratio=4, slice_num=32, use_te=True, time_input=False,
                 plus=False, include_local_features=False, radii=None, neighbors_in_radius=None, n_hidden_local=32,
                 structured_shape=None, attention_type="GALE", concrete_dropout=False, state_mixing_mode="weighted",
                 activation_checkpointing=False, checkpointing_ratio=1.0,
                 activation_checkpointing_components=("blocks",)):
        super().__init__()
        assert not use_te and isinstance(activation_checkpointing, bool) and structured_shape is None
        assert not include_local_features or geometry_dim == 3
        assert len(radii) == len(neighbors_in_radius) and n_hidden % n_head == 0
        self.dims = geometry_dim, global_dim
        self.a = torch.nn.Linear(functional_dim, n_hidden)
        self.g = torch.nn.Linear(geometry_dim, n_hidden)
        self.c = torch.nn.Linear(global_dim, n_hidden) if global_dim else None
        self.b = torch.nn.Linear(2 * n_hidden, out_dim)

    def forward(self, local_embedding, local_positions=None, global_embedding=None, geometry=None, time=None):
        B, N, _ = local_embedding.shape
        assert time is None and geometry.shape == (B, N, self.dims[0])
        assert (global_embedding is None) == (self.dims[1] is None)
        h = torch.tanh(self.a(local_embedding))
        ctx = torch.tanh(self.g(geometry)).mean(1, keepdim=True)
        if global_embedding is not None:
            assert global_embedding.shape == (B, 1, self.dims[1])
            ctx = ctx + torch.tanh(self.c(global_embedding))
        return self.b(torch.cat([h, (h.mean(1, keepdim=True) + ctx).expand_as(h)], -1))


STAND_INS = {"transolver": ("transolver", "Transolver", _StandIn),
             "geotransolver": ("geotransolver", "GeoTransolver", _GeoStandIn)}


def _build(name, spec, norm, **extra):
    """The model, small; (None, why) if its library is missing or it is not written."""
    params = {k: v for k, v in SMALL.items() if k in MODELS.get(name).Params.__dataclass_fields__}
    params.update(extra)
    torch.manual_seed(0)
    try:
        return build_model(dict(type=name, params=params), spec, norm), None
    except (ImportError, NotImplementedError) as e:
        why = type(e).__name__
    if name not in STAND_INS:
        return None, why
    sub, cls_name, cls = STAND_INS[name]
    mods = {"physicsnemo": types.ModuleType("physicsnemo"), "physicsnemo.models": types.ModuleType("models"),
            "physicsnemo.models." + sub: types.ModuleType(sub)}
    setattr(mods["physicsnemo.models." + sub], cls_name, cls)
    sys.modules.update(mods)
    try:
        return build_model(dict(type=name, params=params), spec, norm), why
    finally:
        for k in mods:
            del sys.modules[k]


def _models(spec, norm):
    """(name, model, on the stand-in?) of every model that can be built here; the others' names and why."""
    out, skipped = [], []
    for name in MODELS.names():
        m, why = _build(name, spec, norm)
        if m is None:
            skipped.append("%s (%s)" % (name, why))
        else:
            out.append((name, m, why is not None))
    return out, skipped


def _report(done, skipped):
    real = [n for n, _, s in done if not s]
    return "checked %s; wrapper only, on a stand-in: %s; not run: %s" % (
        ", ".join(real), ", ".join(n for n, _, s in done if s) or "-", ", ".join(skipped) or "-")


# ---- batches ----
def _items(version=1):
    cache, lungs = helpers.cache_with_runs()
    spec = features.get_spec(version)
    ds = GraphDataset(lungs, spec)
    return [ds[("run", cache.runs("test_a")[0].path, 0, False)], ds[("run", cache.runs("test_b")[1].path, 1, True)]], spec


def _batch(version=1):
    items, spec = _items(version)
    b = Collate(spec.id)(items)
    return b, spec, Normaliser.for_spec(spec).fit([b])


def _cut(item, n):
    """The item's first n nodes as a graph of its own (another size, for the models only)."""
    keep = (item["edge_index"] < n).all(0)
    return dict(item, n=n, edge_index=item["edge_index"][:, keep], edge_attr=item["edge_attr"][keep],
                **{k: item[k][:n] for k in ("x", "y", "node_type", "pos", "vol")})


def test_contract_every_model():
    done = []
    for version in (1, 2):
        b, spec, norm = _batch(version)
        done, skipped = _models(spec, norm)
        for name, m, stand_in in done:
            U = m(b)
            assert U.shape == (b.x.shape[0], 3) and torch.isfinite(U).all(), name
            assert float(U[b.clamped].detach().abs().max()) == 0.0, name
            U.pow(2).mean().backward()
            g = [p.grad for p in m.parameters() if p.requires_grad]
            assert g and all(x is not None and torch.isfinite(x).all() for x in g), name
            assert torch.equal(checkpoint.normaliser_state(dict(model_state=m.state_dict()))["out_scale"],
                               norm.out_scale)
            if not stand_in:
                buf = io.BytesIO()
                torch.save(dict(model=m.describe(), model_state=m.state_dict()), buf)
                buf.seek(0)
                m2 = load_model(torch.load(buf, weights_only=False))
                assert torch.equal(m2(b), m(b).detach()), name
            b.spec_id = "v0:other"
            try:
                m(b)
                raise AssertionError("%s accepted another feature spec" % name)
            except ValueError:
                pass
            b.spec_id = spec.id
    assert "mgn_torch" in [n for n, _, _ in done]
    return _report(done, skipped)


def test_batch_geometry():
    """The batch's physical geometry: mm, relative to the hilum, mirrored with the lung; moved by to(); an error in a
    batch without it."""
    items, spec = _items()
    b = Collate(spec.id)([items[0], _cut(items[1], 700)])
    s = StaticStore(helpers.prepared_lungs()).get("test_a")
    p0, p1 = b.split(b.pos)
    assert torch.allclose(p0 + b.origin[0], s.pos, atol=1e-4) and torch.equal(b.split(b.vol)[0], s.vol_node)
    assert torch.allclose(p1, p0[:700] * torch.tensor([-1.0, 1.0, 1.0]), atol=1e-4)             # the mirrored lung
    size = b.box[0, 1] - b.box[0, 0]
    assert 50 < float(size.min()) and float(size.max()) < 400 and torch.allclose(size, s.pos.amax(0) - s.pos.amin(0),
                                                                                 atol=1e-3)
    d = b.to("cpu", torch.float64)
    assert d.pos.dtype == d.vol.dtype == d.box.dtype == torch.float64 and d.ptr.dtype == torch.int64
    assert d.graphs is b.graphs and d.spec_id == b.spec_id
    b.pos = None
    try:
        b.geometry("vol", "pos")
        raise AssertionError("a batch without coordinates accepted")
    except ValueError as e:
        assert "no pos" in str(e)
    return "extent %s mm" % " x ".join("%.0f" % v for v in size)


def test_per_graph():
    """ragged.per_graph: the node order kept, equal sizes in one call, gradients through."""
    sizes, calls = [3, 5, 3, 4], []
    ptr = torch.tensor([0, 3, 8, 11, 15])
    x = torch.arange(15.0)[:, None].requires_grad_(True)

    def fn(a, c):
        calls.append(tuple(a.shape))
        return a + 100 * c + a.mean(1, keepdim=True)
    y = per_graph(fn, ptr, x, torch.ones(15, 1))
    want = torch.cat([t + 100 + t.mean() for t in x.detach().split(sizes)])
    assert torch.allclose(y, want) and sorted(calls) == [(1, 4, 1), (1, 5, 1), (2, 3, 1)], calls
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))


def test_graphs_of_different_sizes():
    """Two graphs of different sizes in one batch = each alone; a change in one does not reach the other; the nodes
    in another order give the same displacements in that order."""
    items, spec = _items(2)
    items[1] = _cut(items[1], 700)
    coll = Collate(spec.id)
    b = coll(items)
    done, skipped = _models(spec, Normaliser.for_spec(spec).fit([b]))
    worst = 0.0
    for name, m, _ in done:
        m.eval()
        with torch.no_grad():
            U = b.split(m(b))
            tol = 1e-5 * float(m.norm.out_scale.max()) + 1e-5 * float(U[0].abs().max())
            for it, u in zip(items, U):
                d = float((m(coll([it])) - u).abs().max())
                worst = max(worst, d)
                assert d < tol, (name, d)
            other = coll([dict(items[0], x=items[0]["x"] + 1.0), items[1]])
            V = b.split(m(other))
            assert float((V[1] - U[1]).abs().max()) < tol and float((V[0] - U[0]).abs().max()) > 10 * tol, name
            n = items[0]["n"]
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(n)
            p = dict(items[0], edge_index=inv[items[0]["edge_index"]],
                     **{k: items[0][k][perm] for k in ("x", "y", "node_type", "pos", "vol")})
            assert float((m(coll([p])) - U[0][perm]).abs().max()) < tol, name
    return "%s; batch vs alone %.0e mm" % (_report(done, skipped), worst)


def test_load_and_stiffness_reach_the_output():
    """Another load and another node stiffness (features v2) change every model's output: the wrappers pass them (an
    untrained output says nothing more)."""
    items, spec = _items(2)
    coll = Collate(spec.id)
    norm = Normaliser.for_spec(spec).fit([coll(items)])
    done, skipped = _models(spec, norm)
    names = [n for n in spec.node for _ in range(features.NODE_DIMS[n])]
    for name, m, _ in done:
        m.eval()
        with torch.no_grad():
            U = m(coll(items))
            for ch in ("q_node", "q0", "stiffness"):
                x = items[0]["x"].clone()
                x[:, names.index(ch)] += 1.0
                assert float((m(coll([dict(items[0], x=x), items[1]])) - U).abs().max()) > 1e-6, (name, ch)
    return _report(done, skipped)


def test_losses_on_predictions():
    """Every loss on a prediction near the FEM's (admissible: no graph skipped) gives finite gradients in the model."""
    b, spec, norm = _batch()
    store = StaticStore(helpers.prepared_lungs())
    done, skipped = _models(spec, norm)
    for name, m, _ in done:
        for loss in LOSSES.names():
            term = LOSSES.build({"type": loss, "params": {"margin": 1.0}} if loss == "admissibility" else {"type": loss},
                                store=store, device="cpu", dtype=torch.float32)
            m.zero_grad()
            v, logs = term(b.y + 1e-3 * m(b), b)
            assert torch.isfinite(v) and float(v.detach()) > 0 and not logs.get("skipped_graphs"), (name, loss, logs)
            v.backward()
            g = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
            assert torch.isfinite(g).all() and float(g.abs().max()) > 0, (name, loss)
    return _report(done, skipped)


def test_prediction_is_the_trainings():
    """Surrogate.predict on a lung and its loads = the model on the dataset's batches (the same sample assembly)."""
    from eurelaps_gnn.inference.surrogate import Surrogate
    cache, lungs = helpers.cache_with_runs()
    b, spec, norm = _batch()
    store = StaticStore(lungs)
    done, skipped = _models(spec, norm)
    for name, m, _ in done:
        m.eval()
        with torch.no_grad():
            want = b.split(m(b))
        sur = Surrogate(m, device="cpu")
        for info, w in zip(b.graphs, want):
            u = sur.predict(store[info.key], [info.load, info.load])
            assert all(float((torch.as_tensor(x) - w).abs().max()) < 1e-4 for x in u), name
    return _report(done, skipped)


def test_geotransolver_inputs():
    """GeoTransolver's wrapper: the geometry context = coordinates + the spec's static channels (the right columns of
    x), the globals as one token; its variants build and run; impossible settings refused."""
    from eurelaps_gnn.models.geotransolver import GEOMETRY, channels
    b, spec, norm = _batch(2)
    cols = channels(spec, GEOMETRY)
    names = [n for n in spec.node for _ in range(features.NODE_DIMS[n])]
    assert [names[i] for i in cols] == [n for n in names if n in GEOMETRY] and len(cols) == 3 + 3 + 1 + 1 + 3 + 1
    runs = []
    for extra in ({}, dict(geometry_channels=False), dict(global_context=False),
                  dict(geometry_channels=False, local_features=True, local_hidden=8)):
        m, why = _build("geotransolver", spec, norm, **extra)
        if m is None:
            return "not run (%s)" % why
        U = m(b)
        assert U.shape == (b.x.shape[0], 3) and torch.isfinite(U).all(), extra
        runs.append("stand-in" if why else "physicsnemo")
    P = MODELS.get("geotransolver").Params
    for bad in (dict(local_features=True), dict(attention="other"), dict(local_radii_mm=[5.0]),
                dict(hidden=16, heads=3)):
        try:
            P(**bad)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass
    return "4 variants on %s" % runs[0]


def test_latent_grid_pairs():
    """GINO's neighbour search on the regular grid = the distance matrix, two graphs, points near the border included."""
    from eurelaps_gnn.models.gino import LatentGrid
    g = LatentGrid((5, 7, 9))
    gen = torch.Generator().manual_seed(0)
    pos = (torch.rand(300, 3, generator=gen) * 2 - 1) * g.mid
    graph = (torch.arange(300) >= 120).long()
    n = []
    for r in (1.0, 1.5, 2.0, 2.7):
        node, point, d2 = g.pairs(pos, graph, r, chunk=77)
        d = torch.cdist(pos, g.points)
        want = torch.nonzero(d <= r)
        want = {(i, p + int(graph[i]) * g.size) for i, p in want.tolist()}
        assert set(zip(node.tolist(), point.tolist())) == want and len(node) == len(want), r
        assert torch.allclose(d2.sqrt(), d[node, point % g.size], atol=1e-5)
        n.append(len(node))
    return "pairs %s" % n


def _gino(spec, normaliser, **extra):
    return _build("gino", spec, normaliser, **extra)


def test_gino_is_neuralops():
    """The wrapper's forward = neuralop's GINO.forward (its own neighbour search and reduction) on the same layers and a
    coarse grid, without the volume weights that GINO does not have."""
    try:
        from neuralop.models import GINO
    except ImportError as e:
        return "not run (%s)" % type(e).__name__
    items, spec = _items(2)
    b = Collate(spec.id)([_cut(items[0], 400)])
    norm = Normaliser.for_spec(spec).fit([b])
    kw = dict(grid=[9, 11, 14], modes=[4, 4, 4], spacing_mm=30.0, in_radius_mm=45.0, out_radius_mm=40.0)
    worst = 0.0
    for fade in ("half_cos", None):
        m, _ = _gino(spec, norm, volume_weights=False, occupancy=False, out_weighting=fade, **kw)
        torch.manual_seed(0)
        ref = GINO(in_channels=spec.node_dim(), out_channels=3, in_gno_radius=1.5, out_gno_radius=40 / 30,
                   gno_weighting_function=fade, fno_in_channels=spec.node_dim(), fno_n_modes=(4, 4, 4),
                   fno_hidden_channels=16, fno_n_layers=2, gno_embed_channels=8, gno_embed_max_positions=16,
                   in_gno_channel_mlp_hidden_layers=[16], out_gno_channel_mlp_hidden_layers=[16],
                   gno_use_open3d=False, gno_use_torch_scatter=False)
        for mine, its in ((m.gno_in, ref.gno_in), (m.lifting, ref.lifting), (m.fno, ref.fno_blocks),
                          (m.gno_out, ref.gno_out), (m.projection, ref.projection)):
            its.load_state_dict(mine.state_dict())
        x = norm.node(b.x)
        xyz = (b.pos - b.box[0].mean(0)) / 30.0
        with torch.no_grad():
            got = m.core(b, x, None, None)
            want = ref(input_geom=xyz[None], latent_queries=m.grid.points.reshape(1, 9, 11, 14, 3),
                       output_queries=xyz[None], x=x[None])[0]
        d = float((got - want).abs().max() / want.abs().max())
        worst = max(worst, d)
        assert d < 1e-4, (fade, d)
    return "relative difference %.0e" % worst


def test_gino_options():
    """GINO's variants run; checkpointing changes nothing; a shifted lung gives the same output (the grid follows it);
    a lung larger than the grid and impossible settings are refused."""
    b, spec, norm = _batch(2)
    m, why = _gino(spec, norm)
    if m is None:
        return "not run (%s)" % why
    U = m(b)
    U.square().mean().backward()
    ck, _ = _gino(spec, norm, checkpoint=True)
    V = ck(b)
    V.square().mean().backward()
    assert torch.allclose(U, V) and all(torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-7)
                                        for p, q in zip(m.parameters(), ck.parameters()))
    moved = _gino(spec, norm)[0].to("cpu", torch.float32)          # as the trainer and the evaluations move a model
    assert any(p.is_complex() for p in moved.parameters()) and torch.equal(moved(b), U)
    d = _gino(spec, copy.deepcopy(norm))[0].to(torch.float64)
    assert torch.allclose(d(b.to("cpu", torch.float64)).float(), U, atol=1e-4 * float(norm.out_scale.max()))
    far = b.to("cpu")
    far.pos, far.box = b.pos + 500.0, b.box + 500.0
    assert torch.allclose(m(far), U, atol=1e-3 * float(norm.out_scale.max()))
    for extra in (dict(volume_weights=False), dict(occupancy=False), dict(out_weighting=None), dict(fno_norm="group_norm")):
        assert torch.isfinite(_gino(spec, norm, **extra)[0](b)).all(), extra
    small, _ = _gino(spec, norm, grid=[12, 12, 12])
    try:
        small(b)
        raise AssertionError("a lung larger than the grid accepted")
    except ValueError as e:
        assert "latent grid" in str(e)
    P = MODELS.get("gino").Params
    for bad in (dict(grid=[8, 8]), dict(modes=[64, 8, 8]), dict(out_radius_mm=5.0), dict(out_weighting="box"),
                dict(fno_norm="batch")):
        try:
            P(**bad)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass


if __name__ == "__main__":
    helpers.run(globals())
