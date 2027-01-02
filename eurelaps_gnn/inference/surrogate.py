"""A trained surrogate ready to predict: the model, its feature spec and normaliser (in its weights), the ranges it
was trained on. Built from a training run folder, a checkpoint, or an exported model file (export.py)."""

import logging
import math
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import collate, sample_item
from ..data.static import require_supported, static_from_arrays, tet_scale_of
from ..models.base import load_model

log = logging.getLogger(__name__)

MODEL_FILE_FORMAT = "eurelaps_gnn.model"          # export.py's files
POSITIONS = {"supine": (0.0, 1.0, 0.0), "prone": (0.0, -1.0, 0.0),
             "left_lateral": (1.0, 0.0, 0.0), "right_lateral": (-1.0, 0.0, 0.0)}    # = generate.sampling


def pick_device(name=None):
    """name, or cuda > mps > cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def static_of(cfg, problem, lung_id=None):
    """The LungStatic of a lung straight from its eurelaps_lung config and setup (what prepare writes to
    static.npz, here in memory: a new patient needs no prepare)."""
    from ..prepare import barrier_phi
    from ..prepare.static import build_static
    require_supported(cfg, lung_id or cfg.patient)
    if not problem.has_wall_field:
        raise ValueError("%s: problem.npz has no wall field (the surrogate's features need it)" % cfg.setup_dir)
    meta = dict(lung_id=lung_id or str(cfg.patient), patient_id=str(cfg.patient), dataset="predict", scanner=None,
                side=None)
    arrays = build_static(cfg, problem, barrier_phi(cfg), 1.0, meta, tet_scale_of(cfg, problem))  # sign: unused here
    return static_from_arrays(arrays, cfg.output_dir)


def _angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def load_state(path):
    """A model file or a checkpoint. Only a checkpoint still in its training run's folder (random states, numpy objects)
    may hold more than tensors and plain values: loading such a file can run code, so a file from elsewhere (downloaded)
    is refused."""
    path = Path(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        if path.parent.name == "checkpoints" and (path.parent.parent / "config_used_train.json").is_file():
            return torch.load(path, map_location="cpu", weights_only=False)
        raise ValueError("%s holds more than weights and plain values: not loaded, it could run code. A model file: "
                         "export it again (scripts/export_model.py); a checkpoint: give its run folder" % path) from e


class Surrogate:
    """model: a SurrogateModel (models/base.py); ranges: the training ranges (export.training_ranges) or None;
    source: where it came from (a dict for the summaries)."""

    def __init__(self, model, ranges=None, source=None, device=None, batch=16):
        self.device = pick_device(device)
        self.model = model.to(self.device, torch.float32).eval()
        self.spec = model.spec
        self.ranges, self.source, self.batch = ranges, dict(source or {}), batch
        self.passes, self.seconds = 0, 0.0

    @classmethod
    def load(cls, path, device=None, checkpoint="best", batch=16):
        """path: a training run folder (its checkpoints/<checkpoint>.pt; the ranges from its config and cache), a
        checkpoint file, or a model file of export.py (ranges inside)."""
        path = Path(path)
        ranges, run_dir = None, None
        if path.is_dir():
            run_dir, path = path, path / "checkpoints" / ("%s.pt" % checkpoint)
        state = load_state(path)
        if state.get("format") == MODEL_FILE_FORMAT:
            ranges = state.get("ranges")
        elif run_dir is not None:
            from .export import training_ranges
            try:
                ranges = training_ranges(run_dir)
            except (OSError, ValueError, KeyError) as e:
                log.warning("training ranges of %s not available (%s): the loads are not checked", run_dir, e)
        else:
            log.warning("%s: a bare checkpoint, no training ranges: the loads are not checked (give the run folder, "
                        "or an exported model file)", path)
        model = load_model(state)
        src = dict(path=str(path), type=state["model"]["type"], epoch=state.get("epoch"))
        src.update(state.get("source") or {})
        return cls(model, ranges, src, device, batch)

    # ---- forward ----
    def predict(self, static, loads):
        """Nodal displacements [mm] (n, 3) float64, one per load (Load of types.py), batched."""
        out = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, len(loads), self.batch):
                items = [sample_item(static, load, self.spec) for load in loads[i:i + self.batch]]
                b = collate(items, self.spec.id).to(self.device, torch.float32)
                U = self.model(b)
                out += [u.detach().cpu().double().numpy() for u in b.split(U)]
        self.passes += len(loads)
        self.seconds += time.time() - t0
        return out

    # ---- the training ranges ----
    def check(self, load, static):
        """Warnings (strings) for a full load (lam = 1) outside what the model was trained on: it extrapolates
        silently otherwise (GNN_PLAN.md 10)."""
        r = self.ranges
        if not r:
            return ["no training ranges known: the load is not checked"]
        w = []

        def box(name, v, lo, hi, fmt="%.3g"):
            if lo is not None and hi is not None and not lo * (1 - 1e-6) <= v <= hi * (1 + 1e-6):
                w.append(("%s " + fmt + " outside the training range [" + fmt + ", " + fmt + "]") % (name, v, lo, hi))
        q0, s_g = load.q0 * load.lam, load.s_g * load.lam
        box("q0", q0, *r["q0"])
        if r.get("s_g"):
            box("gravity slope s_g", s_g, *r["s_g"])
        if r.get("phi"):
            box("compression limit phi", static.phi, *r["phi"], fmt="%.3f")
        if r.get("nu") is not None:
            nu = r["nu"]
            lo, hi = (nu, nu) if not isinstance(nu, (list, tuple)) else nu
            box("nu", load.nu, lo, hi)
        if load.turn not in [t for t, p in (r.get("turn") or {}).items() if p > 0]:
            w.append("turn %s: not in the training data (%s)" % (load.turn, r.get("turn")))
        ref = r.get("reference")
        if isinstance(ref, str) and ref in POSITIONS and _angle_deg(load.e_ref, POSITIONS[ref]) > 1.0:
            w.append("CT position (gravity %s) is not the training's %s" % (list(load.e_ref), ref))
        a = self.collapse_angle(load.e_col, static.side)
        if a is not None and a > 1.0:
            w.append("collapse position (gravity %s) %.0f deg from the positions of the training data"
                     % ([round(v, 3) for v in load.e_col], a))
        return w

    def collapse_angle(self, e_col, side):
        """Angle [deg] from e_col to the nearest collapse direction of the training law (0 inside it)."""
        from ..generate.sampling import lateral
        r = self.ranges or {}
        cls = {k for k, p in (r.get("collapse") or {}).items() if p > 0}
        if not cls:
            return None
        best = []
        if "supine" in cls:
            best.append(_angle_deg(e_col, POSITIONS["supine"]))
        if "prone" in cls:
            best.append(_angle_deg(e_col, POSITIONS["prone"]))
        if "lateral_up" in cls:
            best.append(_angle_deg(e_col, lateral(side, True)))
        if "lateral_down" in cls:
            best.append(_angle_deg(e_col, lateral(side, False)))
        if "cone" in cls:                                # cone around supine or lateral up, then a head tilt
            spread = float(r.get("cone_deg", 0.0)) + max(abs(float(t)) for t in r.get("tilt_x_deg", [0.0]))
            for axis in (POSITIONS["supine"], lateral(side, True)):
                best.append(max(0.0, _angle_deg(e_col, axis) - spread))
        return min(best)

    def describe(self):
        return dict(self.source, device=str(self.device), forward_passes=self.passes,
                    forward_s=round(self.seconds, 3), ranges=self.ranges)
