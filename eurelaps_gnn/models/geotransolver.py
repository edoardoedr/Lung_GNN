"""PhysicsNeMo's GeoTransolver (NEURAL_OPERATORS_PLAN.md phase C): Transolver's slice attention (learned groups of
nodes, every node sees the whole lung in each block) made GALE, geometry-aware: in every block the slices also
attend (cross-attention) to context tokens built once from the geometry (per node, projected onto slices) and from
the global values (per graph), the two mixed by a learned gate. Optional: multi-scale local features (ball queries
around each node, warp). Written against nvidia-physicsnemo 2.3.0 (source read 2026-12-29):
forward(local_embedding (B, N, C), local_positions (B, N, 3) | None, global_embedding (B, Ng, Cg) | None,
geometry (B, N, Cgeo) | None); no padding mask, hence one call per graph size (ragged.per_graph); use_te=False.

Inputs, against Transolver (which takes every node channel + the coordinates, concatenated at the input):
- local embedding: every node channel of the FeatureSpec, normalised (as Transolver: the load is there too);
- geometry: the coordinates relative to the hilum in one physical scale (coord_scale_mm) + the static geometric
  channels of the spec (`GEOMETRY`: node type, normal, hilum distance, wall gap / direction, v2 stiffness),
  normalised: the context the attention reads in every block, not only at the input;
  (with local_features: the coordinates only, PhysicsNeMo's ball query takes the geometry as points);
- local features (optional): around each node, its neighbours' coordinates within each radius (ball query over the
  geometry points), through an MLP, concatenated to the hidden state;
- global: the graph's globals (the load: q0, s_g, e_ref, e_col, turn, nu, phi), normalised, as one token.
"""

from dataclasses import dataclass, field

import torch

from ..data.features import NODE_DIMS
from ..registry import MODELS
from .base import SurrogateModel
from .ragged import per_graph

# the node channels that describe the lung (not the load): the geometry context, with the coordinates
GEOMETRY = ("type_onehot", "normal", "hilum_dist", "wall_gap", "wall_dir", "stiffness")


def channels(spec, names):
    """Column indices of x holding the spec's node channels among `names` (in the spec's order)."""
    out, at = [], 0
    for k in spec.node:
        d = NODE_DIMS[k]
        if k in names:
            out.extend(range(at, at + d))
        at += d
    return out


@MODELS.register("geotransolver")
class GeoTransolverPhysicsNeMo(SurrogateModel):
    @dataclass
    class Params:
        hidden: int = 128
        blocks: int = 6
        heads: int = 4
        slices: int = 32
        mlp_ratio: int = 4
        activation: str = "gelu"
        dropout: float = 0.0
        coord_scale_mm: float = 100.0
        attention: str = "GALE"             # GALE | GALE_FA | GALE_FPP (PhysicsNeMo's attention_type)
        state_mixing: str = "weighted"      # how self- and cross-attention are mixed (state_mixing_mode)
        geometry_channels: bool = True      # the spec's GEOMETRY channels in the geometry context (False: coordinates only)
        global_context: bool = True         # the globals as a context token
        local_features: bool = False        # multi-scale ball-query features (warp)
        local_radii_mm: list = field(default_factory=lambda: [5.0, 25.0])
        local_neighbors: list = field(default_factory=lambda: [8, 32])
        local_hidden: int = 32
        checkpoint_ratio: float = 0.0       # share of the blocks with activation checkpointing

        def __post_init__(self):
            if self.heads < 1 or self.hidden % self.heads:
                raise ValueError("hidden (%d): a multiple of heads (%d)" % (self.hidden, self.heads))
            if not 0.0 <= self.checkpoint_ratio <= 1.0 or not self.coord_scale_mm > 0:
                raise ValueError("checkpoint_ratio: in [0, 1]; coord_scale_mm: > 0")
            if self.attention not in ("GALE", "GALE_FA", "GALE_FPP"):
                raise ValueError("attention: GALE, GALE_FA or GALE_FPP, not %r" % self.attention)
            if len(self.local_radii_mm) != len(self.local_neighbors) or not all(r > 0 for r in self.local_radii_mm):
                raise ValueError("local_radii_mm (> 0) and local_neighbors: one per scale")
            if self.local_features and self.geometry_channels:
                raise ValueError("local_features: geometry_channels false (PhysicsNeMo's ball query takes the "
                                 "geometry as 3-d points)")
            if self.local_features and (self.hidden + self.local_hidden * len(self.local_radii_mm)) % self.heads:
                raise ValueError("hidden + local_hidden x scales: a multiple of heads")

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        from physicsnemo.models.geotransolver import GeoTransolver
        p = params
        self.geo_cols = channels(spec, GEOMETRY) if p.geometry_channels else []
        self.net = GeoTransolver(
            functional_dim=spec.node_dim(), out_dim=3, geometry_dim=3 + len(self.geo_cols),
            global_dim=spec.global_dim() if p.global_context else None, n_layers=p.blocks, n_hidden=p.hidden,
            dropout=p.dropout, n_head=p.heads, act=p.activation, mlp_ratio=p.mlp_ratio, slice_num=p.slices,
            use_te=False, include_local_features=p.local_features,
            radii=[r / p.coord_scale_mm for r in p.local_radii_mm], neighbors_in_radius=list(p.local_neighbors),
            n_hidden_local=p.local_hidden, attention_type=p.attention, state_mixing_mode=p.state_mixing,
            activation_checkpointing=p.checkpoint_ratio > 0, checkpointing_ratio=float(p.checkpoint_ratio))

    def core(self, batch, x, edge_attr, glob):
        p = self.params
        pos = batch.geometry("pos") / p.coord_scale_mm
        geo = torch.cat([pos, x[:, self.geo_cols]], 1) if self.geo_cols else pos
        g = glob[batch.graph] if p.global_context else x[:, :0]       # per node: per_graph splits by nodes

        def call(fx, xyz, geometry, gl):
            return self.net(fx, local_positions=xyz if p.local_features else None,
                            global_embedding=gl[:, :1] if p.global_context else None, geometry=geometry)
        return per_graph(call, batch.ptr, x, pos, geo, g)
