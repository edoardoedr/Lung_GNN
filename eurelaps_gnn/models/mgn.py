"""PhysicsNeMo's MeshGraphNet (GNN_PLAN.md 6.2): the code base of the GNN. PhysicsNeMo is imported only here,
when the model is built; its graph type (DGL in older releases, PyTorch Geometric in newer ones) is built from
batch.edge_index inside this file, so nothing else depends on it.

NOT YET RUN: PhysicsNeMo is not installed on the development Mac. Check the constructor arguments against the
pinned version (M0) before the first training; the contract tests (tests/test_models.py) run it when installed.
"""

from dataclasses import dataclass

import torch

from ..registry import MODELS
from .base import SurrogateModel


def _graph(edge_index, n_nodes):
    """The graph object of the installed PhysicsNeMo: PyG Data if torch_geometric is there, else DGL."""
    src, dst = edge_index
    try:
        from torch_geometric.data import Data
        return Data(edge_index=edge_index, num_nodes=n_nodes)
    except ImportError:
        import dgl
        return dgl.graph((src, dst), num_nodes=n_nodes)


@MODELS.register("mgn_physicsnemo")
class MeshGraphNetPhysicsNeMo(SurrogateModel):
    @dataclass
    class Params:
        hidden: int = 128
        blocks: int = 15
        mlp_layers: int = 2
        aggregation: str = "sum"
        activation: str = "silu"

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        from physicsnemo.models.meshgraphnet import MeshGraphNet
        p = params
        self.net = MeshGraphNet(
            input_dim_nodes=spec.node_dim(), input_dim_edges=spec.edge_dim(), output_dim=3,
            processor_size=p.blocks, mlp_activation_fn=p.activation, num_layers_node_processor=p.mlp_layers,
            num_layers_edge_processor=p.mlp_layers, hidden_dim_processor=p.hidden, hidden_dim_node_encoder=p.hidden,
            num_layers_node_encoder=p.mlp_layers, hidden_dim_edge_encoder=p.hidden,
            num_layers_edge_encoder=p.mlp_layers, hidden_dim_node_decoder=p.hidden,
            num_layers_node_decoder=p.mlp_layers, aggregation=p.aggregation)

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
