"""GINO, the geometry-informed neural operator (Li et al. 2023; NEURAL_OPERATORS_PLAN.md phase D): a graph kernel
integral (GNO) from the mesh nodes to a regular latent grid, Fourier layers (FNO) on the grid, where every point sees
the whole lung, and a second GNO from the grid back to the nodes. The layers are those of neuraloperator's
`neuralop.models.GINO` (imported only here, when the model is built; written against 2.0.0, source read 2026-12-31);
its forward is not used, for four reasons:
- its neighbour search without Open3D is the dense distance matrix (28800 grid points x 58k nodes at 3.5 mm: 7 GB a
  copy, several copies): here the pairs come from the regular grid (`LatentGrid.pairs`);
- its reduction needs torch_scatter's segment_csr on the GPU (the server's is built for the CPU), else it is a Python
  loop over the grid points: here `index_add`, the same sums;
- it takes one geometry per call: here the graphs of a batch are integrated together, each on a grid of its own;
- its state_dict carries a non-tensor "_metadata" that a module holding it cannot load back: only its layers are kept.
tests/test_models.py (test_gino_is_neuralops) compares the two.

The latent grid is the same box in mm for every lung (`grid` points every `spacing_mm`), centred on the lung's bounding
box: the lung's size stays visible, and a Fourier mode has the same wavelength in every lung. The Fourier layers are
periodic (period = grid x spacing): the margin around the lung separates its two ends. A lung larger than the grid is an
error. Coordinates enter the kernels in units of the spacing, with sinusoidal embeddings (wavelengths 2 pi 2^k spacings).

Inputs: every node channel of the FeatureSpec, normalised (the load and the stiffness are among them), through the input
GNO; `volume_weights`: a mean weighted by the nodal volumes (the integral over the lung, whatever the node density; else
the plain mean, as GINO); `occupancy`: the share of the ball around each grid point filled by the lung (the nodal volumes)
as a latent channel (the mean alone hides where the lung ends). `out_weighting`: the output kernel fades to 0 at its
radius (mollified GNO), without it a node's displacement jumps where a grid point enters its ball. The displacement of a
node comes from the grid only: details finer than the spacing (a stiff tree between two grid points) are averaged.
"""

import itertools
import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..registry import MODELS
from .base import SurrogateModel

EMBED_BASE = 2.0            # ratio between the wavelengths of the coordinate embedding
WEIGHTINGS = ("half_cos", "bump", "quadr", "quartic", "octic")


class LatentGrid(nn.Module):
    """A regular grid centred at 0, lengths in units of its spacing."""

    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(int(n) for n in shape)
        self.size = math.prod(self.shape)
        self.register_buffer("mid", torch.tensor([(n - 1) / 2 for n in self.shape]), persistent=False)
        self.register_buffer("points", torch.stack(torch.meshgrid(
            *[torch.arange(n) - (n - 1) / 2 for n in self.shape], indexing="ij"), -1).reshape(-1, 3), persistent=False)

    def pairs(self, pos, graph, radius, chunk=65536):
        """(node, grid point, squared distance) of every pair within `radius`; the grid of graph b holds the points
        b * size ... (b + 1) * size - 1."""
        m = math.floor(radius + 0.5)
        off = [o for o in itertools.product(range(-m, m + 1), repeat=3) if math.hypot(*o) <= radius + math.sqrt(3) / 2]
        off = torch.tensor(off, device=pos.device)
        n = torch.tensor(self.shape, device=pos.device)
        out = []
        for at in range(0, len(pos), chunk):
            p = pos[at:at + chunk]
            idx = (p + self.mid).round().long()[:, None] + off                       # (chunk, offsets, 3)
            d2 = (idx - self.mid - p[:, None]).square().sum(-1)
            i, k = torch.nonzero((d2 <= radius ** 2) & ((idx >= 0) & (idx < n)).all(-1), as_tuple=True)
            g = idx[i, k]
            out.append((i + at, (g[:, 0] * n[1] + g[:, 1]) * n[2] + g[:, 2] + graph[at + i] * self.size, d2[i, k]))
        return tuple(torch.cat(t) for t in zip(*out))


def integrate(block, y, x, f, src, dst, weight):
    """The kernel integral of a neuralop GNOBlock (transform "linear") over given pairs: at every point of x, the sum
    over its pairs (src in y, dst in x) of weight k(y, x) f(y)."""
    k = block.integral_transform.channel_mlp(torch.cat([block.pos_embedding(y)[src], block.pos_embedding(x)[dst]], -1))
    return k.new_zeros(len(x), k.shape[1]).index_add(0, dst, k * f[src] * weight[:, None])


@MODELS.register("gino")
class GINONeuralOperator(SurrogateModel):
    @dataclass
    class Params:
        hidden: int = 32                    # channels of the Fourier layers
        blocks: int = 4                     # Fourier layers
        modes: list = field(default_factory=lambda: [8, 10, 12])     # per axis (x, y, z), both signs counted
        grid: list = field(default_factory=lambda: [24, 30, 40])     # latent points per axis (x left-right, y, z)
        spacing_mm: float = 10.0
        in_radius_mm: float = 20.0
        out_radius_mm: float = 15.0
        in_mlp: list = field(default_factory=lambda: [80, 80, 80])   # hidden widths of the input kernel
        out_mlp: list = field(default_factory=lambda: [128, 128])    # and of the output kernel
        embed: int = 8                      # frequencies of the coordinate embedding
        volume_weights: bool = True
        occupancy: bool = True
        out_weighting: str | None = "half_cos"
        fno_norm: str | None = None         # of the Fourier layers: group_norm | instance_norm
        checkpoint: bool = False            # activation checkpointing of the two GNO (less GPU memory, more time)

        def __post_init__(self):
            if len(self.grid) != 3 or len(self.modes) != 3:
                raise ValueError("grid and modes: three values (x, y, z)")
            if any(m < 2 or m > n for m, n in zip(self.modes, self.grid)):
                raise ValueError("modes: from 2 to the grid's points per axis")
            if not self.spacing_mm > 0 or not self.in_radius_mm > 0:
                raise ValueError("spacing_mm, in_radius_mm: > 0")
            if self.out_radius_mm < self.spacing_mm:
                raise ValueError("out_radius_mm (%g): at least spacing_mm (%g), or nodes would see too few grid points"
                                 % (self.out_radius_mm, self.spacing_mm))
            if self.out_weighting is not None and self.out_weighting not in WEIGHTINGS:
                raise ValueError("out_weighting: null or one of %s" % ", ".join(WEIGHTINGS))
            if self.fno_norm not in (None, "group_norm", "instance_norm"):
                raise ValueError("fno_norm: null, group_norm or instance_norm")

    def __init__(self, params, spec, norm):
        super().__init__(params, spec, norm)
        from neuralop.models import GINO
        p = params
        self.r_in, self.r_out = p.in_radius_mm / p.spacing_mm, p.out_radius_mm / p.spacing_mm
        net = GINO(
            in_channels=spec.node_dim(), out_channels=3, latent_feature_channels=1 if p.occupancy else None,
            in_gno_radius=self.r_in, out_gno_radius=self.r_out, gno_weighting_function=p.out_weighting,
            fno_in_channels=spec.node_dim(), fno_n_modes=tuple(p.modes), fno_hidden_channels=p.hidden,
            fno_n_layers=p.blocks, fno_norm=p.fno_norm, gno_embed_channels=p.embed,
            # frequencies (1 / max_positions)^(2 k / embed) = EMBED_BASE^-k
            gno_embed_max_positions=EMBED_BASE ** (p.embed / 2),
            in_gno_channel_mlp_hidden_layers=list(p.in_mlp), out_gno_channel_mlp_hidden_layers=list(p.out_mlp),
            gno_use_open3d=False, gno_use_torch_scatter=False)
        self.gno_in, self.lifting, self.fno, self.gno_out, self.projection = (
            net.gno_in, net.lifting, net.fno_blocks, net.gno_out, net.projection)
        self.grid = LatentGrid(p.grid)

    def _integrate(self, *args):
        if self.params.checkpoint and torch.is_grad_enabled():
            return checkpoint(integrate, *args, use_reentrant=False)
        return integrate(*args)

    def core(self, batch, x, edge_attr, glob):
        p, G, B = self.params, self.grid.size, batch.num_graphs
        pos, vol, box = batch.geometry("pos", "vol", "box")
        size = (box[:, 1] - box[:, 0]) / p.spacing_mm
        if bool((size > 2 * self.grid.mid).any()):
            raise ValueError("a lung of %s mm does not fit the latent grid (%s points every %g mm): model.params.grid"
                             % (" x ".join("%.0f" % (v * p.spacing_mm) for v in size.amax(0)), self.grid.shape, p.spacing_mm))
        xyz = (pos - box.mean(1)[batch.graph]) / p.spacing_mm
        grid = self.grid.points.repeat(B, 1).to(xyz.dtype)
        with torch.no_grad():
            node, point, _ = self.grid.pairs(xyz, batch.graph, self.r_in)
            w = vol[node] / p.spacing_mm ** 3 if p.volume_weights else torch.ones_like(vol[node])
            total = w.new_zeros(B * G).index_add(0, point, w)
            w = w / total[point]
        h = self._integrate(self.gno_in, xyz, grid, x, node, point, w)
        if p.occupancy:
            filled = total if p.volume_weights else total.new_zeros(B * G).index_add(0, point, vol[node] / p.spacing_mm ** 3)
            h = torch.cat([h, filled[:, None] / (4 / 3 * math.pi * self.r_in ** 3)], 1)
        h = self.lifting(h.reshape(B, *self.grid.shape, -1).permute(0, 4, 1, 2, 3))
        for i in range(p.blocks):
            h = self.fno(h, i)
        h = h.permute(0, 2, 3, 4, 1).reshape(B * G, -1)
        with torch.no_grad():
            node, point, d2 = self.grid.pairs(xyz, batch.graph, self.r_out)
            fade = self.gno_out.integral_transform.weighting_fn
            w = torch.ones_like(d2) if fade is None else fade(d2)
        u = self._integrate(self.gno_out, grid, xyz, h, point, node, w)
        return self.projection(u.T[None])[0].T
