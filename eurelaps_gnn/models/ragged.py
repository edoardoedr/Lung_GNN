"""Models that take dense (B, N, C) tensors, on batches of graphs of different sizes: no padding (the attention
models of PhysicsNeMo have no mask: padded nodes would enter their reductions over the nodes)."""

import torch


def per_graph(fn, ptr, *tensors):
    """fn(*(b, n, C_i) tensors) -> (b, n, C) on each graph of the concatenated node tensors (N, C_i); (N, C) in the
    same node order. Graphs of the same size (a lung at several loads) go in one call, b > 1."""
    p = ptr.tolist()
    sizes = [b - a for a, b in zip(p[:-1], p[1:])]
    groups = {}
    for i, n in enumerate(sizes):
        groups.setdefault(n, []).append(i)
    parts = [t.split(sizes) for t in tensors]
    out = [None] * len(sizes)
    for ids in groups.values():
        y = fn(*(torch.stack([t[i] for i in ids]) for t in parts))
        for k, i in enumerate(ids):
            out[i] = y[k]
    return torch.cat(out)
