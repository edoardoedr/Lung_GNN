"""PhysicsNeMo's Transolver (Wu et al. 2024; GNN_PLAN.md 7.4): attention between learned groups ("slices") of the
nodes, so every node sees the whole lung in each block; the mesh is a point set, its edges are not used. PhysicsNeMo
is imported only here, when the model is built. Written against nvidia-physicsnemo 2.3.0 (source read 2026-12-21):
forward(fx (B, N, C), embedding (B, N, 3)) concatenates the two; no padding mask, hence one call per graph size
(ragged.per_graph); use_te=False = plain torch layers (no Transformer Engine).

Inputs: every node channel of the FeatureSpec, normalised (the load and the global values are among them, on every
node; v2: the stiffness), and the coordinates relative to the hilum in one physical scale for every lung (the lung's
size stays visible).
"""

from dataclasses import dataclass

from ..registry import MODELS
from .base import SurrogateModel
from .ragged import per_graph


@MODELS.register("transolver")
class TransolverPhysicsNeMo(SurrogateModel):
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
        checkpoint_ratio: float = 0.0       # share of the blocks with activation checkpointing (less GPU memory for
                                            # the 3.5 mm graphs, more time)

        def __post_init__(self):
            if self.heads < 1 or self.hidden % self.heads:
                raise ValueError("hidden (%d): a multiple of heads (%d)" % (self.hidden, self.heads))
            if not 0.0 <= self.checkpoint_ratio <= 1.0 or not self.coord_scale_mm > 0:
                raise ValueError("checkpoint_ratio: in [0, 1]; coord_scale_mm: > 0")

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        from physicsnemo.models.transolver import Transolver
        p = params
        self.net = Transolver(
            functional_dim=spec.node_dim(), out_dim=3, embedding_dim=3, n_layers=p.blocks, n_hidden=p.hidden,
            dropout=p.dropout, n_head=p.heads, act=p.activation, mlp_ratio=p.mlp_ratio, slice_num=p.slices,
            use_te=False, activation_checkpointing=p.checkpoint_ratio > 0, checkpointing_ratio=float(p.checkpoint_ratio))

    def core(self, batch, x, edge_attr, glob):
        pos = batch.geometry("pos") / self.params.coord_scale_mm
        return per_graph(lambda fx, xyz: self.net(fx, embedding=xyz), batch.ptr, x, pos)
