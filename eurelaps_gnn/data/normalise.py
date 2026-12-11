"""Normalisation of the inputs and of the output (as in MeshGraphNets): mean / SD per input channel, a scale
only (mean 0) per output component, so that the hard clamp U = 0 acts on the physical displacement. Fitted once
on the warm-up data, frozen, stored with the model (buffers)."""

import torch
from torch import nn

MIN_SD = 1e-6


class Normaliser(nn.Module):
    def __init__(self, node_dim, edge_dim, global_dim):
        super().__init__()
        self.register_buffer("node_mean", torch.zeros(node_dim))
        self.register_buffer("node_sd", torch.ones(node_dim))
        self.register_buffer("edge_mean", torch.zeros(edge_dim))
        self.register_buffer("edge_sd", torch.ones(edge_dim))
        self.register_buffer("glob_mean", torch.zeros(global_dim))
        self.register_buffer("glob_sd", torch.ones(global_dim))
        self.register_buffer("out_scale", torch.ones(3))
        self.register_buffer("fitted", torch.tensor(False))

    @classmethod
    def for_spec(cls, spec):
        return cls(spec.node_dim(), spec.edge_dim(), spec.global_dim())

    def fit(self, batches):
        """batches: an iterable of Batch (targets needed for the output scale; without any it stays 1)."""
        acc = {k: [0, 0.0, 0.0] for k in ("node", "edge", "glob", "out")}

        def add(k, t):
            t = t.detach().double()
            a = acc[k]
            a[0] += t.shape[0]
            a[1] = a[1] + t.sum(0)
            a[2] = a[2] + (t * t).sum(0)

        for b in batches:
            add("node", b.x)
            add("edge", b.edge_attr)
            add("glob", b.globals)
            if b.y is not None:
                add("out", b.y[b.free])
        for k, (m, sd) in dict(node=("node_mean", "node_sd"), edge=("edge_mean", "edge_sd"),
                               glob=("glob_mean", "glob_sd")).items():
            n, s, ss = acc[k]
            if n == 0:
                continue
            mean = s / n
            var = torch.clamp(ss / n - mean * mean, min=0.0)
            getattr(self, m).copy_(mean.float())
            getattr(self, sd).copy_(torch.where(var.sqrt() > MIN_SD, var.sqrt(), torch.ones_like(var)).float())
        n, s, ss = acc["out"]
        if n:
            rms = (ss / n).sqrt()                       # scale only: the mean stays 0
            self.out_scale.copy_(torch.where(rms > MIN_SD, rms, torch.ones_like(rms)).float())
        self.fitted.fill_(True)
        return self

    def node(self, x):
        return (x - self.node_mean) / self.node_sd

    def edge(self, e):
        return (e - self.edge_mean) / self.edge_sd

    def glob(self, g):
        return (g - self.glob_mean) / self.glob_sd

    def output(self, out):
        """Normalised network output -> displacement in mm."""
        return out * self.out_scale

    def summary(self):
        return dict(out_scale_mm=[round(float(v), 4) for v in self.out_scale],
                    fitted=bool(self.fitted))
