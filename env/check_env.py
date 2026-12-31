#!/usr/bin/env python
"""Check the training env (env/setup_server.sh): versions, the GPU, torch_scatter on it, PhysicsNeMo's
MeshGraphNet forward + backward on a batch of our size (time and memory per step), its Transolver on one lung of
each mesh size, GINO the same, the FEM's libraries.

    python env/check_env.py [--graphs 16] [--nodes 1200] [--cpu]

Exit 1 if a check fails. Then: python tests/test_models.py (our wrapper, the contract test).
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

FAILED = []


def check(name, fn):
    try:
        msg = fn()
        print("OK   %-28s %s" % (name, msg or ""))
    except Exception as e:
        FAILED.append(name)
        print("FAIL %-28s %s: %s" % (name, type(e).__name__, e))


def version(mod):
    def f():
        m = importlib.import_module(mod)
        return "%s  %s" % (getattr(m, "__version__", "?"), Path(m.__file__).parent)
    return f


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("torch sees no GPU (torch %s, built for CUDA %s)" % (torch.__version__, torch.version.cuda))
    p = torch.cuda.get_device_properties(0)
    return "%s, %.0f GB, CUDA %s, torch %s" % (p.name, p.total_memory / 2 ** 30, torch.version.cuda, torch.__version__)


def scatter(device):
    def f():
        import torch
        import torch_scatter
        src = torch.randn(1000, 8, device=device)
        idx = torch.randint(0, 50, (1000,), device=device)
        out = torch_scatter.scatter(src, idx, dim=0, dim_size=50, reduce="sum")
        ref = torch.zeros(50, 8, device=device).index_add_(0, idx, src)
        assert torch.allclose(out, ref, atol=1e-5)
        return "sum on %s = index_add_" % device
    return f


def mesh_batch(graphs, nodes, device):
    """A batch shaped like ours: per graph ~nodes nodes, ~13 directed edges per node (tet mesh, both ways)."""
    import torch
    ei, off = [], 0
    for _ in range(graphs):
        src = torch.randint(0, nodes, (nodes * 13 // 2,))
        dst = (src + torch.randint(1, 40, src.shape)) % nodes
        ei.append(torch.stack([torch.cat([src, dst]), torch.cat([dst, src])]) + off)
        off += nodes
    return torch.cat(ei, 1).to(device), off


def physicsnemo_mgn(graphs, nodes, device):
    def f():
        import torch
        from physicsnemo.models.meshgraphnet import MeshGraphNet
        from torch_geometric.data import Data
        torch.manual_seed(0)
        ei, n = mesh_batch(graphs, nodes, device)
        # node / edge dims of features v1 (29 node, 4 edge channels)
        x, e = torch.randn(n, 29, device=device), torch.randn(ei.shape[1], 4, device=device)
        net = MeshGraphNet(input_dim_nodes=29, input_dim_edges=4, output_dim=3, processor_size=15,
                           mlp_activation_fn="silu", hidden_dim_processor=128, aggregation="sum").to(device)
        g = Data(edge_index=ei, num_nodes=n)
        opt = torch.optim.Adam(net.parameters(), 1e-4)
        times = []
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(4):
            t0 = time.time()
            out = net(x, e, g)
            loss = out.square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        assert out.shape == (n, 3) and torch.isfinite(out).all()
        mem = " peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30) if device == "cuda" else ""
        return "%d graphs x %d nodes, %d edges: %.3f s / step (after the first)%s, %.2f M parameters" % (
            graphs, nodes, ei.shape[1], min(times[1:]), mem, sum(p.numel() for p in net.parameters()) / 1e6)
    return f


def physicsnemo_transolver(nodes, device):
    """Transolver (models/transolver.py's arguments and defaults) on one lung of `nodes` nodes: features v2 (30 node
    channels) + coordinates, forward + backward, without and with activation checkpointing."""
    def f():
        import torch
        from physicsnemo.models.transolver import Transolver
        x, pos = torch.randn(1, nodes, 30, device=device), torch.randn(1, nodes, 3, device=device)
        out = []
        for ck in (False, True):
            torch.manual_seed(0)
            net = Transolver(functional_dim=30, out_dim=3, embedding_dim=3, n_layers=6, n_hidden=128, n_head=4,
                             slice_num=32, use_te=False, activation_checkpointing=ck).to(device)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                t0 = time.time()
                y = net(x, embedding=pos)
                y.square().mean().backward()
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t0)
            assert y.shape == (1, nodes, 3) and torch.isfinite(y).all()
            mem = ", peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30) if device == "cuda" else ""
            out.append("%s%.3f s / graph%s" % ("checkpointed " if ck else "", min(times[1:]), mem))
            del net, y
        return "%d nodes: %s" % (nodes, "; ".join(out))
    return f


def gino(nodes, device):
    """GINO (models/gino.py, its defaults: neuralop's layers, our neighbour search) on one lung-sized cloud of `nodes`
    nodes, features v2: forward + backward, without and with activation checkpointing."""
    def f():
        import torch

        from eurelaps_gnn.data.features import get_spec
        from eurelaps_gnn.models import build_model
        from eurelaps_gnn.types import Batch
        spec = get_spec(2)
        size = torch.tensor([141.0, 187.0, 252.0])                  # mm, the median training lung
        pos = (torch.rand(nodes, 3) - 0.5) * size
        no = torch.zeros(nodes, dtype=torch.bool)
        b = Batch(x=torch.randn(nodes, spec.node_dim()), edge_attr=torch.zeros(0, spec.edge_dim()),
                  edge_index=torch.zeros(2, 0, dtype=torch.int64), graph=torch.zeros(nodes, dtype=torch.int64),
                  ptr=torch.tensor([0, nodes]), clamped=no, free=~no, surface=no,
                  globals=torch.zeros(1, spec.global_dim()), y=None, graphs=[None], pos=pos,
                  vol=torch.full((nodes,), float(size.prod()) / nodes),
                  box=torch.stack([pos.amin(0), pos.amax(0)])[None]).to(device)
        out = []
        for ck in (False, True):
            torch.manual_seed(0)
            net = build_model(dict(type="gino", params=dict(checkpoint=ck)), spec).to(device, torch.float32)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                t0 = time.time()
                y = net(b)
                y.square().mean().backward()
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t0)
            assert y.shape == (nodes, 3) and torch.isfinite(y).all()
            mem = ", peak %.1f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30) if device == "cuda" else ""
            out.append("%s%.3f s / graph%s" % ("checkpointed " if ck else "", min(times[1:]), mem))
            del net, y
        return "%d nodes: %s" % (nodes, "; ".join(out))
    return f


def edge_direction():
    """PhysicsNeMo aggregates on edge_index[1], as mgn_torch: one edge 0 -> 1, node 0 gets no message."""
    import torch
    from physicsnemo.models.meshgraphnet import MeshGraphNet
    from torch_geometric.data import Data
    torch.manual_seed(0)
    net = MeshGraphNet(input_dim_nodes=2, input_dim_edges=1, output_dim=1, processor_size=1).eval()
    g = Data(edge_index=torch.tensor([[0], [1]]), num_nodes=2)
    x = torch.zeros(2, 2)
    e = torch.zeros(1, 1)
    base = net(x, e, g).detach()
    x2 = x.clone()
    x2[1] = 1.0                                   # change the destination only: node 0 must not see it
    out = net(x2, e, g).detach()
    assert torch.allclose(out[0], base[0]) and not torch.allclose(out[1], base[1])
    return "messages go edge_index[0] -> edge_index[1]"


def eurelaps_lung():
    import eurelaps_lung
    from eurelaps_lung.fem import torch_physics  # noqa: F401
    return "%s  %s" % (getattr(eurelaps_lung, "__version__", "?"), Path(eurelaps_lung.__file__).parent)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", type=int, default=16)
    ap.add_argument("--nodes", type=int, default=1200)
    ap.add_argument("--cpu", action="store_true", help="run the model checks on the CPU (no GPU here)")
    a = ap.parse_args()
    dev = "cpu" if a.cpu else "cuda"
    print("python %s" % sys.version.split()[0])
    check("torch", version("torch"))
    if not a.cpu:
        check("GPU", gpu)
    for m in ("physicsnemo", "torch_geometric", "torch_scatter", "neuralop"):
        check(m, version(m))
    check("torch_scatter on " + dev, scatter(dev))
    check("MGN edge direction", edge_direction)
    check("PhysicsNeMo MGN on " + dev, physicsnemo_mgn(a.graphs, a.nodes, dev))
    for n in (a.nodes, 14700, 58000):             # 10 mm; 3.5 mm: the mean lung and the largest
        check("PhysicsNeMo Transolver on " + dev, physicsnemo_transolver(n, dev))
        check("GINO (neuraloperator) on " + dev, gino(n, dev))
    check("eurelaps_lung", eurelaps_lung)
    for m in ("eurelaps_gnn", "vtk", "itk", "SimpleITK", "netgen", "pyacvd", "nvmath", "warp", "scipy", "numpy"):
        check(m, version(m))
    print("%d failed%s" % (len(FAILED), ": " + ", ".join(FAILED) if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
