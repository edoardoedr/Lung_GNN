"""The dataset: a descriptor (data/samplers.py) -> one graph's tensors; collate -> Batch (GNN_PLAN.md 5b.1).

The dataset has no state that the growing cache could make stale: each DataLoader worker keeps its own
StaticStore (the lungs it has seen) and an LRU of open run files.
"""

import functools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..types import TURNS, Batch, Load
from . import features
from .cache import open_run
from .static import StaticStore


@functools.lru_cache(maxsize=64)
def _run(path):
    return open_run(path)


def sample_item(static, load, spec, U=None, meta=None):
    """One graph's tensors from a lung and a load, what `collate` takes: the only place where a sample is
    assembled (the training, the evaluations and the prediction see the same representation)."""
    x, e, g, info = features.build(static, load, spec)
    if meta is not None:
        info.meta = meta
    pos = static.pos - static.hilum_center
    return dict(x=x, edge_attr=e, edge_index=static.edge_index, globals=g, info=info, y=U,
                node_type=static.node_type, n=static.n_nodes, pos=pos, vol=static.vol_node,
                origin=static.hilum_center, box=torch.stack([pos.amin(0), pos.amax(0)]))


class GraphDataset(Dataset):
    """folders: {lung_id: prepared folder}; spec: FeatureSpec; generate: GenerateConfig (source "loads")."""

    def __init__(self, folders, spec, generate=None, static_cache=None):
        self.folders, self.spec, self.generate = dict(folders), spec, generate
        self.static_cache = static_cache
        self._store = None
        self._tissue = {}

    @property
    def store(self):
        if self._store is None:                       # built in the process that uses it
            self._store = StaticStore(self.folders, static_cache=self.static_cache)
        return self._store

    def __len__(self):                                # the samplers decide what an epoch is
        return 0

    def __getitem__(self, item):
        kind = item[0]
        if kind == "run":
            _, path, k, mirrored = item
            r = _run(str(path))
            lung_id = str(r["lung_id"])
            load = Load(q0=float(r["q0"]), s_g=float(r["s_g"]), lam=float(r["lam"][k]),
                        e_ref=tuple(float(v) for v in r["e_ref"]), e_col=tuple(float(v) for v in r["e_col"]),
                        turn=TURNS[int(r["turn"])], nu=float(r["nu"]))
            U = torch.from_numpy(np.array(r["U"][k], np.float32))
            meta = dict(seed=int(r["seed"]), frame=int(k), run=str(path),
                        volume_ratio=float(r["volume_ratio"][k]), J_min=float(r["J_min"][k]))
        elif kind == "load":
            _, lung_id, seed, lam, mirrored = item
            load, U, meta = self._drawn_load(lung_id, seed, lam), None, dict(seed=int(seed), lam=float(lam))
        else:
            raise ValueError("unknown descriptor %r" % (item,))
        static = self.store.get(lung_id, mirrored)
        if mirrored:
            load = load.mirrored()
            if U is not None:
                U = U * torch.tensor([-1.0, 1.0, 1.0])
        return sample_item(static, load, self.spec, U, dict(meta, lung_id=lung_id, mirrored=bool(mirrored)))

    def _drawn_load(self, lung_id, seed, lam):
        """A load of the generation law without a FEM solve (physics-only training)."""
        from eurelaps_lung.config import released_direction
        from eurelaps_lung.fem.load import RHO_G, gravity_terms

        from ..generate import sampling
        s = self.store.get(lung_id)
        rep = json.loads((Path(self.folders[lung_id]) / "prepare_report.json").read_text())
        d = sampling.draw(self.generate.sampling, self.generate.seed, lung_id, rep["side"], seed)
        if lung_id not in self._tissue:
            raw = json.loads((Path(self.folders[lung_id]) / "lung.json").read_text())
            self._tissue[lung_id] = float(raw.get("physics", {}).get("tissue_density", 200.0))
        eA = released_direction(np.asarray(d.e_ref), np.asarray(d.e_col), d.turn)
        _, L, _ = gravity_terms(s.tri_centroid, s.tri_area, s.free_tri, eA, np.asarray(d.e_col))
        s_g = self._tissue[lung_id] * RHO_G * L / d.E_Pa
        return Load(q0=d.q0, s_g=s_g, lam=float(lam), e_ref=d.e_ref, e_col=d.e_col, turn=d.turn, nu=d.nu)


def collate(items, spec_id=""):
    """Concatenate graphs: node offsets on edge_index, graph index per node, ptr."""
    sizes = [it["n"] for it in items]
    ptr = torch.tensor([0] + list(np.cumsum(sizes)), dtype=torch.int64)
    ei = torch.cat([it["edge_index"] + ptr[i] for i, it in enumerate(items)], dim=1)
    nt = torch.cat([it["node_type"] for it in items])
    ys = [it["y"] for it in items]
    if all(y is None for y in ys):
        y = None
    elif any(y is None for y in ys):
        raise ValueError("a batch mixes samples with and without targets")
    else:
        y = torch.cat(ys)
    return Batch(x=torch.cat([it["x"] for it in items]), edge_attr=torch.cat([it["edge_attr"] for it in items]),
                 edge_index=ei, graph=torch.repeat_interleave(torch.arange(len(items)), torch.tensor(sizes)),
                 ptr=ptr, clamped=nt == 2, free=nt != 2, surface=nt >= 1,
                 globals=torch.stack([it["globals"] for it in items]), y=y,
                 graphs=[it["info"] for it in items], spec_id=spec_id,
                 pos=torch.cat([it["pos"] for it in items]), vol=torch.cat([it["vol"] for it in items]),
                 origin=torch.stack([it["origin"] for it in items]), box=torch.stack([it["box"] for it in items]))


class Collate:
    """Picklable collate_fn with the spec id."""

    def __init__(self, spec_id):
        self.spec_id = spec_id

    def __call__(self, items):
        return collate(items, self.spec_id)
