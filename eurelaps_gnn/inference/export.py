"""A training run's checkpoint -> one self-contained model file (GNN_PLAN.md 6.2b, 10): what main_predict.py and the
3D Slicer extension load without the training's config, cache or PhysicsNeMo.

    {"format": "eurelaps_gnn.model", "version": 1,
     "model": {type, params, spec}, "model_state": {...},       the weights with the normaliser (norm.*)
     "ranges": training_ranges(run),                              what the loads are checked against
     "source": {run, checkpoint, epoch, best, ...}, "versions": ...}

The file can be published: it opens with torch.load(weights_only=True) (only tensors and plain Python values: no code can
hide in it, and surrogate.py accepts nothing else from a model file), and it names the run and the checkpoint without
their folders, never the lung of --check-lung (`public_source`).

mgn_physicsnemo weights are converted to mgn_torch (the same network in plain torch: models/mgn_torch.py), so the
file needs torch only. The layout of PhysicsNeMo 2.3.0's MeshGraphNet (read 2026-12-15, tag v2.3.0):
node_encoder / edge_encoder / node_decoder = MeshGraphMLP (`.model` = Linear, act, ..., Linear[, LayerNorm]; the
decoder without norm); processor.processor_layers = [edge block, node block] x processor_size; the edge MLP takes
[edge, src node, dst node] (as mgn_torch), the node MLP [aggregated edges, node] (mgn_torch: [node, aggregated]:
the columns of its first weight are swapped). Messages edge_index[0] -> [1] in both.

transolver (PhysicsNeMo's too) becomes transolver_torch, which keeps PhysicsNeMo's parameter names: the weights pass as
they are. geotransolver and gino have no plain-torch version yet (to_torch=False keeps their type).
"""

import json
import re
from pathlib import Path

import numpy as np
import torch

from .surrogate import MODEL_FILE_FORMAT

FILE_VERSION = 1


# ---- the training ranges ----
def training_ranges(run_dir):
    """What a run was trained on: the generation law (q0, E, positions, turn, nu, frames), and over its training
    lungs the gravity slope s_g of the runs (cache index) and the compression limit phi (prepare reports)."""
    from ..config import TrainConfig, load
    from ..data import generation_settings
    from ..data.cache import Cache
    run_dir = Path(run_dir)
    raw = json.loads((run_dir / "config_used_train.json").read_text())
    base = raw.get("_base_dir") or str(Path(__file__).resolve().parents[2] / "configs" / "train")
    cfg, _, _ = load(TrainConfig, raw, base_dir=base)
    gen, _ = generation_settings(cfg)
    s = gen.sampling
    split = json.loads((run_dir / "split.json").read_text())
    train = list(split["train"])
    out = dict(q0=list(s.q0), E_Pa=list(s.E_Pa), reference=s.reference, collapse=dict(s.collapse),
               cone_deg=s.cone_deg, tilt_x_deg=list(s.tilt_x_deg), turn=dict(s.turn), nu=s.nu, frames=gen.frames,
               train_lungs=len(train), s_g=None, phi=None)
    from ..data.static import find_lungs
    folders = find_lungs(cfg.data.lungs, cfg.base_dir)
    reports = [json.loads((folders[l] / "prepare_report.json").read_text()) for l in train if l in folders]
    phis = [float(r.get("phi", 0.0)) for r in reports]
    if phis:
        out["phi"] = [min(phis), max(phis)]
    meshes = set()
    for r in reports:                                       # the Netgen size of the training meshes
        f = Path(r.get("setup_dir", "")) / "setup_summary.json"
        if r.get("setup_dir") and f.is_file():
            m = json.loads(f.read_text()).get("mesh_size_mm")
            if m is not None:
                meshes.add(float(m))
    out["mesh_size_mm"] = meshes.pop() if len(meshes) == 1 else (sorted(meshes) or None)
    root = cfg.path(cfg.data.cache.dir)
    if (root / cfg.data.cache.generation / "generation.json").is_file():
        cache = Cache(root, cfg.data.cache.generation, check_versions=False)
        sg = [float(e.params["s_g"]) for l in train for e in cache.runs(l, ("ok", "failed")) if "s_g" in e.params]
        if sg:
            out["s_g"] = [float(np.min(sg)), float(np.max(sg))]
    return out


# ---- PhysicsNeMo MeshGraphNet -> mgn_torch ----
_PN = [(re.compile(r"^net\.node_encoder\.model\.(.+)$"), "enc_v.{0}"),
       (re.compile(r"^net\.edge_encoder\.model\.(.+)$"), "enc_e.{0}"),
       (re.compile(r"^net\.node_decoder\.model\.(.+)$"), "dec.{0}")]
_PN_BLOCK = re.compile(r"^net\.processor\.processor_layers\.(\d+)\.(edge_mlp|node_mlp)\.model\.(.+)$")


def physicsnemo_to_torch(state, hidden):
    """The state dict of an mgn_physicsnemo model -> that of the same mgn_torch model (normaliser keys kept)."""
    out = {}
    for k, v in state.items():
        if k.endswith("_extra_state"):                         # Transformer Engine's LayerNorm bookkeeping
            continue
        if k.startswith("norm."):
            out[k] = v
            continue
        m = _PN_BLOCK.match(k)
        if m:
            layer, kind, rest = int(m.group(1)), m.group(2), m.group(3)
            if (kind == "edge_mlp") != (layer % 2 == 0):
                raise ValueError("%s: PhysicsNeMo's processor alternates edge (even) and node (odd) blocks" % k)
            if kind == "node_mlp" and rest == "0.weight":     # [aggregated, node] -> [node, aggregated]
                if v.shape[1] != 2 * hidden:
                    raise ValueError("%s: %s, expected (%d, %d)" % (k, tuple(v.shape), hidden, 2 * hidden))
                v = torch.cat([v[:, hidden:], v[:, :hidden]], dim=1)
            out["blocks.%d.%s.%s" % (layer // 2, "edge" if kind == "edge_mlp" else "node", rest)] = v
            continue
        for pat, fmt in _PN:
            m = pat.match(k)
            if m:
                out[fmt.format(m.group(1))] = v
                break
        else:
            raise ValueError("mgn_physicsnemo -> mgn_torch: unexpected key %s" % k)
    return out


def to_torch_model(state):
    """(model description, state dict) in plain torch of a checkpoint's model (mgn_torch, transolver_torch kept as
    they are)."""
    d = state["model"]
    if d["type"] in ("mgn_torch", "transolver_torch"):
        return d, state["model_state"]
    if d["type"] == "transolver":
        params = {k: v for k, v in d["params"].items() if k != "checkpoint_ratio"}        # the training's memory only
        weights = {k: v for k, v in state["model_state"].items() if not k.endswith("_extra_state")}
        return dict(d, type="transolver_torch", params=params), weights
    if d["type"] != "mgn_physicsnemo":
        raise ValueError("no plain-torch version of model %s (export with to_torch=False)" % d["type"])
    p = d["params"]
    params = dict(hidden=p.get("hidden", 128), blocks=p.get("blocks", 15), mlp_layers=p.get("mlp_layers", 2),
                  activation=p.get("activation", "silu"), aggregation=p.get("aggregation", "sum"))
    return dict(d, type="mgn_torch", params=params), physicsnemo_to_torch(state["model_state"], params["hidden"])


# ---- the file ----
def plain(v):
    """v with plain Python values only (torch's version string, numpy's numbers and Path are classes of their own, which
    weights_only=True refuses); tensors detached, on the CPU."""
    if isinstance(v, torch.Tensor):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {plain(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, (str, Path)):
        return str.__str__(str(v))
    raise TypeError("a model file holds tensors and plain values, not %s" % type(v).__name__)


def public_source(record):
    """What the file says of its origin: the export's record without folders and without the check's lung."""
    out = dict(record, run=Path(record["run"]).name, checkpoint=Path(record["checkpoint"]).name)
    if "check" in record:
        out["check"] = {k: v for k, v in record["check"].items() if k != "lung"}
    return out


def max_difference(state_a, state_b, static, loads):
    """Largest nodal difference [mm] between two models (checkpoint-like dicts) on the same loads."""
    from .surrogate import Surrogate
    from ..models.base import load_model
    a = Surrogate(load_model(state_a), device="cpu").predict(static, loads)
    b = Surrogate(load_model(state_b), device="cpu").predict(static, loads)
    return max(float(np.abs(x - y).max()) for x, y in zip(a, b))


def export(run_dir=None, out=None, checkpoint="best", to_torch=True, checkpoint_path=None, check_lung=None):
    """Write the model file; returns (path, record), the record with the full paths and the file's sha256 (in the file:
    public_source). run_dir: the training run (its checkpoints/<checkpoint>.pt and
    its ranges); checkpoint_path: another checkpoint file of that run. check_lung: a prepared lung folder on which
    the converted model is compared with the original (needs PhysicsNeMo, for both conversions): the largest
    difference is recorded and must be below 1e-3 mm."""
    from ..models.base import load_model  # noqa: F401  (registry)
    from ..versions import all_versions, file_hash
    run_dir = Path(run_dir)
    ck = Path(checkpoint_path) if checkpoint_path else run_dir / "checkpoints" / ("%s.pt" % checkpoint)
    state = torch.load(ck, map_location="cpu", weights_only=False)
    desc, weights = to_torch_model(state) if to_torch else (state["model"], state["model_state"])
    record = dict(run=str(run_dir), checkpoint=str(ck), epoch=state.get("epoch"), best=state.get("best"),
                  converted_from=state["model"]["type"] if desc["type"] != state["model"]["type"] else None)
    if check_lung is not None and record["converted_from"]:
        from ..data.static import load_static
        from ..generate import sampling
        from ..types import Load
        s = load_static(check_lung)
        loads = [Load(q0=q, s_g=0.3, lam=1.0, e_ref=sampling.POSITIONS["supine"], e_col=e, turn="inflated", nu=0.3)
                 for q in (0.2, 0.8) for e in (sampling.POSITIONS["supine"], sampling.lateral(s.side, True))]
        d = max_difference(state, dict(model=desc, model_state=weights), s, loads)
        record["check"] = dict(lung=str(check_lung), loads=len(loads), max_difference_mm=d)
        if not d < 1e-3:
            raise ValueError("the converted model differs from the original by %.3g mm on %s" % (d, check_lung))
    model_file = dict(format=MODEL_FILE_FORMAT, version=FILE_VERSION, model=desc, model_state=weights,
                      ranges=training_ranges(run_dir), source=public_source(record), versions=all_versions())
    out = Path(out) if out else run_dir / "export" / ("%s_%s.pt" % (run_dir.name, ck.stem))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(plain(model_file), tmp)
    torch.load(tmp, map_location="cpu", weights_only=True)            # an error here, not at the user's
    tmp.replace(out)
    record["sha256"] = file_hash(out, 64)
    return out, record
