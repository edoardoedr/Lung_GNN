"""Transolver in plain torch (Wu et al. 2024; GNN_PLAN.md 7.4): the network of models/transolver.py without PhysicsNeMo,
for the light deployment (3D Slicer has torch, not PhysicsNeMo). Adapted from nvidia-physicsnemo 2.3.0 (Apache-2.0,
physicsnemo/models/transolver/transolver.py and nn/module/physics_attention.py, read 2027-01-01), only what our wrapper
uses: irregular mesh, no time input, no Transolver++, no Transformer Engine.

The modules keep PhysicsNeMo's names (`net.blocks.0.Attn.in_project_x.weight`, ...): a `transolver` checkpoint's weights
load here as they are (inference/export.py), strictly. Do not rename them.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..registry import MODELS
from .base import SurrogateModel
from .mgn_torch import ACT
from .ragged import per_graph


class Mlp(nn.Module):
    def __init__(self, n_in, n_hidden, n_out, act):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_in, n_hidden), ACT[act](), nn.Linear(n_hidden, n_out))

    def forward(self, x):
        return self.layers(x)


class SliceAttention(nn.Module):
    """Each node is shared out among `slices` learned groups (softmax); attention between the groups' mean features;
    back to the nodes with the same shares. Cost linear in the nodes."""

    def __init__(self, dim, heads, slices, dropout):
        super().__init__()
        self.heads, d = heads, dim // heads
        self.temperature = nn.Parameter(torch.full((1, 1, heads, 1), 0.5))
        self.in_project_x = nn.Linear(dim, dim)
        self.in_project_fx = nn.Linear(dim, dim)
        self.in_project_slice = nn.Linear(d, slices)
        self.qkv_project = nn.Linear(d, 3 * d, bias=False)
        self.out_linear = nn.Linear(dim, dim)
        self.out_dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_mid = self.in_project_x(x).unflatten(-1, (self.heads, -1))               # (B, N, H, D)
        fx = self.in_project_fx(x).unflatten(-1, (self.heads, -1))
        w = F.softmax(self.in_project_slice(x_mid) / self.temperature.clamp(0.5, 5.0), dim=-1)     # (B, N, H, S)
        mean = w / (w.sum(1, keepdim=True) + 1e-2)
        token = torch.matmul(mean.permute(0, 2, 3, 1), fx.permute(0, 2, 1, 3))      # (B, H, S, D)
        q, k, v = self.qkv_project(token).chunk(3, dim=-1)
        token = F.scaled_dot_product_attention(q, k, v)
        return self.out_dropout(self.out_linear(torch.einsum("bnhs,bhsd->bnhd", w, token).flatten(2)))


class Block(nn.Module):
    def __init__(self, dim, heads, slices, mlp_ratio, act, dropout, n_out=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.Attn = SliceAttention(dim, heads, slices, dropout)
        self.ln_mlp1 = nn.Sequential(nn.LayerNorm(dim), Mlp(dim, dim * mlp_ratio, dim, act))
        if n_out is not None:                                                       # the last block: the output
            self.ln_mlp2 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_out))
        self.last = n_out is not None

    def forward(self, x):
        x = x + self.Attn(self.ln_1(x))
        x = x + self.ln_mlp1(x)
        return self.ln_mlp2(x) if self.last else x


class Transolver(nn.Module):
    def __init__(self, n_in, n_out, hidden, blocks, heads, slices, mlp_ratio, act, dropout):
        super().__init__()
        self.preprocess = Mlp(n_in, 2 * hidden, hidden, act)
        self.blocks = nn.ModuleList(Block(hidden, heads, slices, mlp_ratio, act, dropout,
                                          n_out if i == blocks - 1 else None) for i in range(blocks))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.preprocess(x)
        for b in self.blocks:
            x = b(x)
        return x


@MODELS.register("transolver_torch")
class TransolverTorch(SurrogateModel):
    @dataclass
    class Params:                           # transolver's, without checkpoint_ratio (it changes the training's memory only)
        hidden: int = 128
        blocks: int = 6
        heads: int = 4
        slices: int = 32
        mlp_ratio: int = 4
        activation: str = "gelu"            # silu | relu | gelu
        dropout: float = 0.0
        coord_scale_mm: float = 100.0

        def __post_init__(self):
            if self.heads < 1 or self.hidden % self.heads:
                raise ValueError("hidden (%d): a multiple of heads (%d)" % (self.hidden, self.heads))
            if self.activation not in ACT:
                raise ValueError("activation: %s" % " | ".join(ACT))
            if self.blocks < 1 or not self.coord_scale_mm > 0:
                raise ValueError("blocks: >= 1; coord_scale_mm: > 0")

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        p = params
        self.net = Transolver(3 + spec.node_dim(), 3, p.hidden, p.blocks, p.heads, p.slices, p.mlp_ratio, p.activation,
                              p.dropout)

    def core(self, batch, x, edge_attr, glob):
        pos = batch.geometry("pos") / self.params.coord_scale_mm
        return per_graph(self.net, batch.ptr, torch.cat([pos, x], -1))
