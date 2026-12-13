"""Contract of every registered model (GNN_PLAN.md 15.4): output shape, hard clamp exactly zero, finite
gradients, save -> load gives the same output, a batch of another feature spec is refused. A model whose
optional library is missing (PhysicsNeMo on the Mac) or that is not written yet is reported, not failed."""

import io

import torch

import helpers

from eurelaps_gnn.data import features
from eurelaps_gnn.data.dataset import Collate, GraphDataset
from eurelaps_gnn.data.normalise import Normaliser
from eurelaps_gnn.models import build_model, load_model
from eurelaps_gnn.registry import MODELS
from eurelaps_gnn.training import checkpoint

SMALL = dict(hidden=16, blocks=2)


def _batch():
    cache, lungs = helpers.cache_with_runs()
    spec = features.get_spec(1)
    ds = GraphDataset(lungs, spec)
    items = [("run", cache.runs("test_a")[0].path, 0, False), ("run", cache.runs("test_b")[1].path, 1, True)]
    b = Collate(spec.id)([ds[i] for i in items])
    return b, spec, Normaliser.for_spec(spec).fit([b])


def test_contract_every_model():
    b, spec, norm = _batch()
    done, skipped = [], []
    for name in MODELS.names():
        cls = MODELS.get(name)
        params = {k: v for k, v in SMALL.items() if k in cls.Params.__dataclass_fields__}
        try:
            m = build_model(dict(type=name, params=params), spec, norm)
        except (ImportError, NotImplementedError) as e:
            skipped.append("%s (%s)" % (name, type(e).__name__))
            continue
        U = m(b)
        assert U.shape == (b.x.shape[0], 3) and torch.isfinite(U).all(), name
        assert float(U[b.clamped].detach().abs().max()) == 0.0, name
        U.pow(2).mean().backward()
        g = [p.grad for p in m.parameters() if p.requires_grad]
        assert g and all(x is not None and torch.isfinite(x).all() for x in g), name
        buf = io.BytesIO()
        torch.save(dict(model=m.describe(), model_state=m.state_dict()), buf)
        buf.seek(0)
        m2 = load_model(torch.load(buf, weights_only=False))
        assert torch.equal(m2(b), m(b).detach()), name
        assert torch.equal(checkpoint.normaliser_state(dict(model_state=m.state_dict()))["out_scale"], norm.out_scale)
        b.spec_id = "v0:other"
        try:
            m(b)
            raise AssertionError("%s accepted another feature spec" % name)
        except ValueError:
            pass
        b.spec_id = spec.id
        done.append(name)
    assert "mgn_torch" in done
    return "checked %s; not run: %s" % (", ".join(done), ", ".join(skipped) or "-")


if __name__ == "__main__":
    helpers.run(globals())
