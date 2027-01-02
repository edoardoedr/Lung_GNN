"""Contract of every registered loss and metric (GNN_PLAN.md 15.4) on real FEM frames: finite value and
gradient; the data loss is zero on the FEM's own U; the physics residual of the FEM's own U is at the Newton
tolerance (Jacobi-scaled, in mm), also in float32 (M4), and large for a perturbed field; the admissibility
term is zero on the FEM's U; the composite loss and its schedules; the loss balancers (synthetic values: their
rules, state round trip, the steps they skip) and the composite with a balancer."""

import numpy as np
import torch

import helpers

from eurelaps_gnn.data import features
from eurelaps_gnn.data.dataset import Collate, GraphDataset
from eurelaps_gnn.data.static import StaticStore
from eurelaps_gnn.losses import CompositeLoss, weight_at
from eurelaps_gnn.registry import BALANCERS, LOSSES, METRICS


def _setup():
    cache, lungs = helpers.cache_with_runs()
    spec = features.get_spec(1)
    ds = GraphDataset(lungs, spec)
    items = [("run", e.path, e.n_frames - 1, m) for e, m in ((cache.runs("test_a")[0], False),
                                                             (cache.runs("test_b")[2], True))]
    return Collate(spec.id)([ds[i] for i in items]), StaticStore(lungs)


def test_every_loss_on_fem_frames():
    b, store = _setup()
    out = []
    for dt in (torch.float64, torch.float32):
        bb = b.to("cpu", dt)
        for name in LOSSES.names():
            term = LOSSES.build({"type": name}, store=store, device="cpu", dtype=dt)
            U = bb.y.clone().requires_grad_(True)
            v, logs = term(U, bb)
            assert torch.isfinite(v), name
            v.backward()
            assert U.grad is not None and torch.isfinite(U.grad).all(), name
            if name == "data_mse":
                assert float(v) == 0.0
            if name == "physics_residual":
                r = logs["residual_mm"]
                assert r < (1e-6 if dt == torch.float64 else 1e-3), (dt, r)
                U2 = (bb.y + 0.02 * torch.randn_like(bb.y)).masked_fill(bb.clamped[:, None], 0.0)
                assert term(U2, bb)[1]["residual_mm"] > 100 * r
                U3 = (bb.y + 20.0 * torch.randn_like(bb.y)).masked_fill(bb.clamped[:, None], 0.0)  # inverted tets
                v3, l3 = term(U3.requires_grad_(True), bb)
                assert l3["skipped_graphs"] == 2 and l3["skipped_fraction"] == 1.0 and float(v3) == 0.0
                v3.backward()
                assert torch.isfinite(U3.grad).all()
                out.append("residual %s %.1e mm" % (str(dt)[6:], r))
            if name == "admissibility":
                assert float(v.detach()) == 0.0 and logs["tets_below_phi"] == 0
    return "; ".join(out)


def test_every_metric():
    b, store = _setup()
    for name in METRICS.names():
        m = METRICS.build({"type": name}, store=store, device="cpu", dtype=torch.float64)
        vals = m(b.y.double(), b.to("cpu", torch.float64))
        assert vals and all(len(v) == b.num_graphs for v in vals.values()), name
        if name == "nodal_error":
            assert max(vals["max"]) == 0.0
        if name == "collapse_percent_error":
            assert max(vals["abs"]) < 1e-9 and min(vals["fem"]) > 1.0
        if name == "surface_distance":
            assert max(vals["assd"]) < 1e-6
            U = b.y.double().clone()
            U[b.surface] += torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)    # surface 1 mm up
            d = m(U, b.to("cpu", torch.float64))["assd"]
            assert all(0.0 < v <= 1.0 + 1e-9 for v in d), d     # <= the point shift: shape distance only
        if name == "physics_residual":
            assert vals["undefined"] == [0.0] * b.num_graphs
            U = (b.y.double() + 20.0 * torch.randn_like(b.y.double())).masked_fill(b.clamped[:, None], 0.0)
            v = m(U, b.to("cpu", torch.float64))                # inverted tets: no residual, counted
            assert vals["mean_mm"] and all(np.isnan(v["mean_mm"])) and v["undefined"] == [1.0] * b.num_graphs
    return ", ".join(METRICS.names())


def test_composite_and_schedules():
    assert weight_at(0.3, 5) == 0.3
    lin = {"schedule": "linear", "from": 0.0, "to": 0.1, "epochs": [0, 20]}
    assert weight_at(lin, 0) == 0.0 and abs(weight_at(lin, 10) - 0.05) < 1e-12 and weight_at(lin, 99) == 0.1
    assert weight_at({"schedule": "step", "epochs": [0, 10], "values": [0.0, 1.0]}, 9) == 0.0
    b, store = _setup()
    cfg = {"terms": [{"type": "data_mse", "weight": 1.0}, {"type": "physics_residual", "weight": lin}]}
    loss = CompositeLoss(cfg, True, store=store, device="cpu", dtype=torch.float64)
    U = b.y.double() + 1.0
    v0, logs0 = loss(U, b.to("cpu", torch.float64))
    assert "physics_residual" not in logs0                  # weight 0 at epoch 0: not computed
    loss.set_epoch(20)
    v1, logs1 = loss(U, b.to("cpu", torch.float64))
    assert abs(float(v1) - (logs1["data_mse"] + 0.1 * logs1["physics_residual"])) < 1e-9
    try:
        CompositeLoss({"terms": [{"type": "data_mse"}]}, False, store=store)
        raise AssertionError("a data term without targets was accepted")
    except ValueError:
        pass



def _decay(n, fast=0.9, slow=0.99):
    """Two terms: 'a' falls fast, 'b' slowly."""
    return [dict(a=fast ** t, b=10.0 * slow ** t) for t in range(n)]


def test_every_balancer():
    out = []
    for name in BALANCERS.names():
        bal = BALANCERS.build({"type": name}, seed=3)
        for vals in _decay(50):
            lam = bal(vals)
            assert abs(sum(lam.values()) - 2.0) < 1e-9 and all(x > 0 for x in lam.values()), (name, lam)
        assert lam["a"] < 1.0 < lam["b"], (name, lam)      # the fast-falling term gets less weight
        # equal relative change of both terms: no preference
        eq = BALANCERS.build({"type": name}, seed=3)
        for t in range(30):
            lam_eq = eq(dict(a=0.95 ** t, b=7.0 * 0.95 ** t))
        assert abs(lam_eq["a"] - 1.0) < 1e-6, (name, lam_eq)          # eps in the ratios
        # a skipped step (a term at 0 or NaN) leaves the state and the multipliers unchanged
        st = bal.state_dict()
        assert bal(dict(a=0.0, b=1.0)) == lam and bal(dict(a=float("nan"), b=1.0)) == lam
        # a state round trip continues identically (the random lookback included)
        twin = BALANCERS.build({"type": name}, seed=99)
        twin.load_state_dict(st)
        nxt = _decay(60)[50:]
        bal.load_state_dict(st)
        assert [bal(v) for v in nxt] == [twin(v) for v in nxt], name
        # a term switched on later starts at 1
        assert bal(dict(a=0.1, b=1.0, c=5.0))["c"] == 1.0
        out.append("%s a %.3f b %.3f" % (name, lam["a"], lam["b"]))
    return "; ".join(out)


def test_relobralo_rule():
    """One step by hand: lam = alpha*(rho*lam_prev + (1-rho)*bal(t,0)) + (1-alpha)*bal(t,t-1)."""
    import numpy as np
    p = dict(alpha=0.5, rho_mean=0.0, temperature=1.0, eps=0.0)  # rho = 0: always looks back to t = 0
    bal = BALANCERS.build({"type": "relobralo", "params": p})
    bal(dict(a=1.0, b=1.0))
    bal(dict(a=0.5, b=1.0))
    lam = bal(dict(a=0.25, b=2.0))

    def sm(z):
        e = np.exp(np.asarray(z) - max(z))
        return 2 * e / e.sum()
    l1 = 0.5 * sm([0.5, 1.0]) + 0.5 * sm([0.5, 1.0])     # step 1: init = prev = (1, 1)
    l2 = 0.5 * sm([0.25, 2.0]) + 0.5 * sm([0.5, 2.0])
    assert np.allclose([lam["a"], lam["b"]], l2) and not np.allclose(l1, l2)


def test_composite_with_balancer():
    import numpy as np
    b, store = _setup()
    bb = b.to("cpu", torch.float64)
    cfg = {"terms": [{"type": "data_mse", "weight": 1.0}, {"type": "admissibility", "weight": 0.5}],
           "balance": {"type": "softadapt"}}
    loss = CompositeLoss(cfg, True, store=store, device="cpu", dtype=torch.float64)
    plain = CompositeLoss(cfg, True, balance=False, store=store, device="cpu", dtype=torch.float64)
    torch.manual_seed(0)
    for k in range(4):
        U = (bb.y + (3.0 - k) * torch.randn_like(bb.y)).masked_fill(bb.clamped[:, None], 0.0).requires_grad_(True)
        v, logs = loss(U, bb)
        lam = (logs["lambda/data_mse"], logs["lambda/admissibility"])
        assert abs(float(v) - (lam[0] * logs["data_mse"] + 0.5 * lam[1] * logs["admissibility"])) < 1e-9
        v.backward()
        assert torch.isfinite(U.grad).all()
    assert not np.allclose(lam, 1.0)
    _, lp = plain(U.detach(), bb)
    assert not any(k.startswith("lambda/") for k in lp)
    for bad in ({"terms": cfg["terms"], "balanse": {}}, {"terms": cfg["terms"], "balance": {"type": "gradnorm"}}):
        try:
            CompositeLoss(bad, True, store=store)
            raise AssertionError("accepted %s" % bad)
        except ValueError:
            pass
    return "softadapt lambda %.3f / %.3f" % lam


def _accelerator():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


def test_store_bounds():
    """StaticStore static_cache / residual_cache: the last N lungs and residuals kept (LRU); an evicted one
    comes back equal."""
    b, direct = _setup()
    lungs = direct.folders
    store = StaticStore(lungs, static_cache=2, residual_cache=1)
    keys = [(k, m) for k in lungs for m in (False, True)]
    first = store.get(*keys[0]).pos.clone()
    for k in keys:
        store.get(*k)
    assert len(store._static) == 2 and keys[0] not in store._static
    assert torch.equal(store.get(*keys[0]).pos, first)
    for k in keys[:2]:
        store.residual(k)
        store.jacobi(k, 0.3)
    assert len(store._residual) == 1 and len(store._jacobi) == 1
    return "%d lungs x mirror through 2 static / 1 residual slots" % len(lungs)


def test_residual_ram():
    """The check of the residuals' RAM (trainer.check_residual_ram): the estimate counts lungs x mirror x the terms'
    residual variants, the store's bound caps it, and a training over data.residual_ram_fraction of the limit is
    refused with the residual_cache that fits."""
    from types import SimpleNamespace as NS
    from eurelaps_gnn.data.static import residual_bytes
    from eurelaps_gnn.runner import memory_limit
    from eurelaps_gnn.training.trainer import check_residual_ram

    _, direct = _setup()
    lungs = sorted(direct.folders)
    one = residual_bytes(direct.residual((lungs[0], False)))
    assert one > 1e6, one                                   # the wall grid alone is MBs
    assert memory_limit() and memory_limit() > 2 ** 30

    def case(loss_types, metrics=(), mirror=True, cap=None, frac=0.5, limit=2 ** 40, device="cpu", dev_cache=None):
        store = StaticStore(direct.folders, device_residuals=dev_cache, residual_cache=cap)
        ctx = dict(store=store, device=device, dtype=torch.float32)
        terms = {"terms": [{"type": t} for t in loss_types]}
        data = NS(store=store, split={"train": lungs[:1], "val": lungs[1:]}, val_loader=object())
        cfg = NS(data=NS(residual_ram_fraction=frac, augment=NS(mirror=mirror)))
        return check_residual_ram(cfg, data, CompositeLoss(terms, True, **ctx), CompositeLoss(terms, True, **ctx),
                                  {m: METRICS.build({"type": m}, **ctx) for m in metrics}, device, limit)

    assert case(["data_mse"]) is None                                          # no residual asked
    assert case(["admissibility"], frac=None) is None                          # no check
    assert case(["admissibility"], device="cuda") is None                      # built on the GPU, not in RAM
    est = case(["admissibility"], ["admissibility", "physics_residual"])
    # train: 1 lung x 2 mirrored x 1 variant; val: 1 lung x 2 variants (the metric's float32 / None is the loss's)
    assert est["entries"] == 2 + 2 and est["kept"] == 4 and est["bytes_each"] >= one, est
    assert case(["admissibility"], cap=1)["kept"] == 1
    limit = int(3 * est["bytes_each"])                       # half of it holds one residual
    try:
        case(["admissibility"], limit=limit)
        raise AssertionError("not refused")
    except ValueError as e:
        assert "data.residual_cache <= 1" in str(e), e
    assert case(["admissibility"], cap=1, limit=limit)["total"] <= limit / 2
    return "a residual %.1f MB; %d entries; refused at a %.0f MB limit, cap 1 fits" % (
        one / 2 ** 20, est["entries"], limit / 2 ** 20)


def test_residual_device_cache():
    """Residuals built in RAM and copied to the device (StaticStore device_residuals, LRU) = built on the device."""
    dev = _accelerator()
    if dev is None:
        return "SKIP no cuda / mps"
    b, direct = _setup()
    lungs = direct.folders
    lru = StaticStore(lungs, device_residuals=1)
    bb = b.to(dev, torch.float32)
    vals = []
    for store in (direct, lru):
        term = LOSSES.build({"type": "physics_residual"}, store=store, device=dev, dtype=torch.float32)
        U = (bb.y + 0.02 * torch.randn(bb.y.shape, generator=torch.Generator().manual_seed(0)).to(dev))
        U = U.masked_fill(bb.clamped[:, None], 0.0).requires_grad_(True)
        v, logs = term(U, bb)
        v.backward()
        vals.append((float(v), U.grad.detach().cpu(), logs["residual_mm"]))
    assert abs(vals[0][0] - vals[1][0]) <= 1e-5 * abs(vals[0][0]), vals
    assert torch.allclose(vals[0][1], vals[1][1], rtol=1e-4, atol=1e-9)
    assert len(lru._on_device) == 1 and len(lru._residual) == 2          # two lungs in RAM, the last on the device
    r = next(iter(lru._on_device.values()))
    assert r.wall.c.device.type == dev and r.fem.device.type == dev
    assert next(iter(lru._residual.values())).wall.c.device.type == "cpu"
    assert len(lru._jacobi_device) == 1 and len(lru._jacobi) == 0       # the device's scalings: bounded as well
    return "%s: loss %.6g = %.6g, residual %.3g mm" % (dev, vals[0][0], vals[1][0], vals[1][2])


if __name__ == "__main__":
    helpers.run(globals())
