"""MeshGraphNet in plain torch (Pfaff et al. 2021; GNN_PLAN.md 6.1, 6.2b): the reference for the PhysicsNeMo
model and the light deployment (3D Slicer has torch, not PhysicsNeMo)."""

from dataclasses import dataclass

import torch
from torch import nn

from ..registry import MODELS
from .base import SurrogateModel

ACT = dict(silu=nn.SiLU, relu=nn.ReLU, gelu=nn.GELU)


def mlp(n_in, n_hidden, n_out, layers=2, norm=True, act="silu"):
    mods, d = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(d, n_hidden), ACT[act]()]
        d = n_hidden
    mods.append(nn.Linear(d, n_out))
    if norm:
        mods.append(nn.LayerNorm(n_out))
    return nn.Sequential(*mods)


class Block(nn.Module):
    def __init__(self, h, layers, act, aggregation):
        super().__init__()
        self.edge = mlp(3 * h, h, h, layers, act=act)
        self.node = mlp(2 * h, h, h, layers, act=act)
        self.aggregation = aggregation

    def forward(self, v, e, src, dst):
        e = e + self.edge(torch.cat([e, v[src], v[dst]], dim=-1))
        agg = torch.zeros_like(v).index_add_(0, dst, e)                 # messages into each node
        if self.aggregation == "mean":
            deg = torch.zeros(v.shape[0], device=v.device, dtype=v.dtype).index_add_(
                0, dst, torch.ones_like(dst, dtype=v.dtype))
            agg = agg / deg.clamp(min=1.0)[:, None]
        v = v + self.node(torch.cat([v, agg], dim=-1))
        return v, e


@MODELS.register("mgn_torch")
class MeshGraphNetTorch(SurrogateModel):
    @dataclass
    class Params:
        hidden: int = 128
        blocks: int = 15
        mlp_layers: int = 2
        activation: str = "silu"
        aggregation: str = "sum"            # sum | mean

        def __post_init__(self):
            if self.activation not in ACT or self.aggregation not in ("sum", "mean"):
                raise ValueError("activation: %s; aggregation: sum | mean" % " | ".join(ACT))

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        p, h = params, params.hidden
        self.enc_v = mlp(spec.node_dim(), h, h, p.mlp_layers, act=p.activation)
        self.enc_e = mlp(spec.edge_dim(), h, h, p.mlp_layers, act=p.activation)
        self.blocks = nn.ModuleList(Block(h, p.mlp_layers, p.activation, p.aggregation) for _ in range(p.blocks))
        self.dec = mlp(h, h, 3, p.mlp_layers, norm=False, act=p.activation)

    def core(self, batch, x, edge_attr, glob):
        src, dst = batch.edge_index
        v, e = self.enc_v(x), self.enc_e(edge_attr)
        for b in self.blocks:
            v, e = b(v, e, src, dst)
        return self.dec(v)
