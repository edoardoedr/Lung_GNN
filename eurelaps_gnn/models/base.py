"""The model interface (GNN_PLAN.md 15.3): a model writes only `core`; the base class owns what every model
must do the same way: input normalisation, output de-normalisation, the hard clamp at the hilum, the feature
spec check, save / load with its Params."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..data.features import FeatureSpec
from ..data.normalise import Normaliser


class SurrogateModel(nn.Module):
    @dataclass
    class Params:
        pass

    def __init__(self, params, spec: FeatureSpec, norm: Normaliser):
        super().__init__()
        self.params, self.spec, self.norm = params, spec, norm

    def core(self, batch, x, edge_attr, glob):
        """Normalised inputs -> normalised output (N, 3). x (N, C_node), edge_attr (E, C_edge), glob (B, C_glob)."""
        raise NotImplementedError

    def forward(self, batch):
        if batch.spec_id and batch.spec_id != self.spec.id:
            raise ValueError("the batch was built with features %s, the model with %s" % (batch.spec_id, self.spec.id))
        out = self.core(batch, self.norm.node(batch.x), self.norm.edge(batch.edge_attr), self.norm.glob(batch.globals))
        U = self.norm.output(out)                               # physical mm
        return U.masked_fill(batch.clamped[:, None], 0.0)       # hard clamp at the hilum

    def to(self, *args, **kwargs):
        """nn.Module.to, but a complex weight (the Fourier layers) stays complex in a real dtype: torch would drop its
        imaginary part, with only a warning."""
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is None or not any(p.is_complex() for p in self.parameters()):
            return super().to(*args, **kwargs)

        def move(t):
            dt = dtype.to_complex() if t.is_complex() else dtype if t.is_floating_point() else None
            return t.to(device, dt, non_blocking)
        return self._apply(move)

    # ---- save / load ----
    def describe(self):
        return dict(type=self.registry_name, params=asdict(self.params), spec=self.spec.to_dict())


def build_model(model_spec, spec, norm=None):
    """model_spec: {"type", "params"} of the config; spec: FeatureSpec; norm: a Normaliser (a new one if None)."""
    from ..registry import MODELS
    return MODELS.build(model_spec, spec=spec, norm=norm if norm is not None else Normaliser.for_spec(spec))


def load_model(state, map_location="cpu"):
    """A model from a checkpoint dict (training/checkpoint.py) or its path."""
    if not isinstance(state, dict):
        state = torch.load(state, map_location=map_location, weights_only=False)
    d = state["model"]
    spec = FeatureSpec.from_dict(d["spec"])
    m = build_model(dict(type=d["type"], params=d["params"]), spec)
    m.load_state_dict(state["model_state"])
    return m
