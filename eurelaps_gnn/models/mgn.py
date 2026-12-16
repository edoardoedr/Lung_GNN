"""PhysicsNeMo's MeshGraphNet (GNN_PLAN.md 6.2): the code base of the GNN. PhysicsNeMo is imported only here,
when the model is built. Written against nvidia-physicsnemo 2.3.0 (read 2026-12-12): constructor arguments as
below; forward(node_features, edge_features, graph) takes a torch_geometric Data only (DGL is gone, a bare
edge_index is refused) and needs torch_scatter; messages go from edge_index[0] to edge_index[1] (our edges are
both directions, as in mgn_torch). Row i of edge_features is column i of edge_index.

The contract test (tests/test_models.py) runs it where PhysicsNeMo is installed (the server env:
env/setup_server.sh); env/check_env.py runs it on the GPU.
"""

from dataclasses import dataclass

import torch

from ..registry import MODELS
from .base import SurrogateModel


def _graph(edge_index, n_nodes):
    """The topology as PhysicsNeMo's GNNs want it: a PyG Data (its node / edge features are ignored)."""
    try:
        from torch_geometric.data import Data
    except ImportError as e:
        raise ImportError("mgn_physicsnemo needs torch_geometric and torch_scatter (pip install "
                          "eurelaps-gnn[physicsnemo]; env/setup_server.sh)") from e
    return Data(edge_index=edge_index, num_nodes=n_nodes)


@MODELS.register("mgn_physicsnemo")
class MeshGraphNetPhysicsNeMo(SurrogateModel):
    @dataclass
    class Params:
        hidden: int = 128
        blocks: int = 15
        mlp_layers: int = 2
        aggregation: str = "sum"
        activation: str = "silu"
        checkpoint_segments: int = 0    # > 0: gradient checkpointing of the processor in that many segments (blocks
                                        # divisible by it): less GPU memory for the 3.5 mm graphs, ~30 % more time

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        from physicsnemo.models.meshgraphnet import MeshGraphNet
        p = params
        extra = {}
        if p.checkpoint_segments:
            if p.checkpoint_segments < 0 or p.blocks % p.checkpoint_segments:
                raise ValueError("checkpoint_segments: a divisor of blocks (%d)" % p.blocks)
            extra["num_processor_checkpoint_segments"] = int(p.checkpoint_segments)
        self.net = MeshGraphNet(
            input_dim_nodes=spec.node_dim(), input_dim_edges=spec.edge_dim(), output_dim=3,
            processor_size=p.blocks, mlp_activation_fn=p.activation, num_layers_node_processor=p.mlp_layers,
            num_layers_edge_processor=p.mlp_layers, hidden_dim_processor=p.hidden, hidden_dim_node_encoder=p.hidden,
            num_layers_node_encoder=p.mlp_layers, hidden_dim_edge_encoder=p.hidden,
            num_layers_edge_encoder=p.mlp_layers, hidden_dim_node_decoder=p.hidden,
            num_layers_node_decoder=p.mlp_layers, aggregation=p.aggregation, **extra)

    def core(self, batch, x, edge_attr, glob):
        return self.net(x, edge_attr, _graph(batch.edge_index, x.shape[0]))


@MODELS.register("bistride_mgn_physicsnemo")
class BiStrideMeshGraphNetPhysicsNeMo(SurrogateModel):
    """Multiscale message passing (GNN_PLAN.md 6.3): needs the mesh hierarchy of PhysicsNeMo's BiStride
    pooling, to be built per lung in prepare (not written yet)."""

    @dataclass
    class Params:
        hidden: int = 128
        blocks: int = 15
        levels: int = 2

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        raise NotImplementedError("bistride_mgn_physicsnemo: the per-lung mesh hierarchy is not built yet "
                                  "(GNN_PLAN.md 6.3, after milestone M5)")
