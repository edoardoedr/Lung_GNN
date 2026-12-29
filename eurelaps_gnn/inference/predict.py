"""The prediction of eurelaps_lung (main_predict.py there, the 3D Slicer extension) with the surrogate in place of
the FEM (GNN_PLAN.md 10). Everything but the solve is eurelaps_lung's, so the two give the same thing for the same
arguments:

    eurelaps_lung.predict.configure   the physics: E from the collapse % (rule) or given, p0 / q0, the CT values
                                      and the compression limit, gravity; the model geometry built when missing
    eurelaps_lung.fem.forward.find_q0 the q0 of a collapse %: the same search, each "solve" a forward pass
    eurelaps_lung.fem.results.write_run, fem.sequence.make_sequence
                                      surface.vtp, state.npz, summary.json, sequence/ (frames, Slicer script), the
                                      structures (tumour, trees) carried by the predicted displacement

The frames of a sequence are the surrogate at lam = k / N (each one forward pass: no load ramp to follow).
Only the prediction: the comparisons with the FEM and with the real collapsed lungs are main_evaluate.py's.
"""

import logging
import time

import numpy as np

from ..types import Load
from .surrogate import Surrogate, static_of

log = logging.getLogger(__name__)


class SurrogateCore:
    """What eurelaps_lung's writers ask of a FEM core (results.write_run, sequence.make_sequence), answered by the
    surrogate. solve(q, nu, body) is only asked at q = lam * q_run (the run's load scaled: the sequence's frames)
    and gives the surrogate at that lam."""

    def __init__(self, surrogate, static, load_at, q_run, problem, barrier):
        self.sur, self.static, self.load_at = surrogate, static, load_at
        self.q_run = np.asarray(q_run, float)
        self.surf = np.asarray(problem.surface_nodes, np.int64)
        X, tets = np.asarray(problem.nodes, float), np.asarray(problem.tets, np.int64)
        self.X, self.tets = X, tets
        self.vol0 = _tet_volumes(X, tets)
        self.barrier = barrier
        self.state = None
        self.q0 = None                                   # the run's q0 (set by forward)

    # the FEM core's interface, as far as the writers use it
    def reset(self):
        self.state = None

    def set_regions(self, labels, n):
        pass

    def set_body(self, direction):
        pass

    def solve(self, q, nu, body=None):
        q = np.asarray(q, float)
        lam = float(np.dot(q, self.q_run) / np.dot(self.q_run, self.q_run))
        if not np.allclose(q, lam * self.q_run, rtol=1e-6, atol=1e-9):
            raise ValueError("the surrogate core solves the run's load scaled (lam q_run) only")
        U = self.sur.predict(self.static, [self.load_at(self.q0, lam)])[0]
        self.state = U.ravel()
        return U[self.surf]

    def get_state(self):
        return self.state

    def stats(self):
        return dict(forward_passes=self.sur.passes, forward_s=round(self.sur.seconds, 3))

    def barrier_report(self, U=None):
        """The FEM core's report (J of the tets against the compression limit) for a predicted displacement, and
        what only a prediction can have: inverted tets."""
        U = self.state if U is None else U
        if U is None:
            return None
        J = _tet_volumes(self.X + np.asarray(U, float).reshape(-1, 3), self.tets) / self.vol0
        out = dict(J_min=float(J.min()), J_volume_mean=float((J * self.vol0).sum() / self.vol0.sum()),
                   tets_inverted=int((J <= 0).sum()))
        if self.barrier is not None:
            phi, onset = float(self.barrier["phi"]), float(self.barrier.get("onset", 0.0))
            act = J < phi + onset
            out.update(phi=phi, onset=onset, tets_active=int(act.sum()), tets_below_phi=int((J < phi).sum()),
                       volume_fraction_active=float(self.vol0[act].sum() / self.vol0.sum()))
        return out

    def export_volume(self, path, state):
        raise NotImplementedError


def _tet_volumes(X, tets):
    a, b, c, d = (X[tets[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def forward(cfg, surrogate):
    """The collapse step of cfg (eurelaps_lung PipelineConfig with every physics parameter given) by the surrogate;
    writes the run as the FEM does; returns the summary."""
    from eurelaps_lung.fem import structures
    from eurelaps_lung.fem.fit import hilum_position
    from eurelaps_lung.fem.forward import find_q0
    from eurelaps_lung.fem.geometry import signed_volume
    from eurelaps_lung.fem.load import LoadModel
    from eurelaps_lung.fem.problem import CollapseProblem
    from eurelaps_lung.fem.results import write_run
    from eurelaps_lung.fem.sequence import make_sequence

    from ..data.features import load_terms

    t0 = time.time()
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    structures.load(cfg, problem)                               # the tumour: checked before predicting
    ph, fc = cfg.physics, cfg.collapse
    if ph.gravity is None:
        raise ValueError("physics.gravity is needed: the surrogate was trained with gravity")
    model = LoadModel(ph, problem, hilum_position(cfg))
    level = model.forward_level()
    static = static_of(cfg, problem)
    E, nu = ph.E_Pa.value, ph.nu.value
    s_g = model.slope_of_E(E)
    g = ph.gravity
    e_ref = tuple(float(v) for v in g["reference"])
    e_col = tuple(float(v) for v in g["collapse"])

    def load_at(q0, lam=1.0):
        return Load(q0=float(q0), s_g=float(s_g), lam=float(lam), e_ref=e_ref, e_col=e_col, turn=g["turn"],
                    nu=float(nu))

    # the surrogate's load is the FEM's (features.load_terms = LoadModel: same p/E on every free triangle)
    q_feat = load_terms(static, load_at(0.37))[0]
    q_fem = level.q_tri(np.array([0.37]))
    free = model.free
    if not np.allclose(q_feat[free], q_fem[free], rtol=1e-6, atol=1e-9):
        raise RuntimeError("the surrogate's load differs from the FEM's (max %.3g p/E)"
                           % np.abs(q_feat[free] - q_fem[free]).max())

    X_ref, tris = problem.reference, problem.tris
    surf = np.asarray(problem.surface_nodes, np.int64)
    V0 = signed_volume(X_ref, tris)
    seen = {}

    def solve(q0):
        U = surrogate.predict(static, [load_at(q0)])[0]
        Us = U[surf]
        r = signed_volume(X_ref + Us, tris) / V0
        seen[float(q0)] = U
        log.info("  q0 %.4f: volume %.1f %% of the inflated one (surrogate)", q0, 100 * r)
        return Us, r

    search = None
    if ph.volume_ratio is None:
        q0 = ph.q0.value if ph.q0 is not None else ph.p0_Pa / E
        Us, _ = solve(q0)
    else:
        q0, Us, search = find_q0(solve, ph.volume_ratio, nu, fc, s_g)
    U = seen[float(q0)]
    warnings = surrogate.check(load_at(q0), static)
    for w in warnings:
        log.warning("outside the training data: %s", w)

    x = np.array([q0])
    core = SurrogateCore(surrogate, static, load_at, level.q_solver(x), problem, ph.barrier)
    core.q0, core.state = q0, U.ravel()
    physics = model.describe(level, x)
    physics["fitted"] = []
    state = dict(Us=Us, solver_state=U.ravel(), q=level.q_solver(x), nu=nu, body=level.body(x),
                 body_direction=model.body_direction, sign=1.0, tri_labels=level.labels.copy(), q_tri=level.q_tri(x),
                 params=x, physics=physics)
    summary = write_run(cfg, problem, core, state, "collapse", dict(
        forward_model="surrogate", surrogate=surrogate.describe(), outside_training=warnings,
        solves=len(seen), failed_solves=0, elapsed_min=(time.time() - t0) / 60, volume_search=search))
    if fc.sequence_frames > 0:
        make_sequence(cfg, fc.sequence_frames, solver=core)
    return summary


def run(config, surrogate, collapse=None, p0=None, E=None, frames=None, run_name="predict_gnn", device=None,
        checkpoint="best", log_name="predict_gnn", rebuild=True, **kw):
    """eurelaps_lung.predict.run with the surrogate: same arguments (kw: params, from_fit, steps, overrides,
    base_dir, emphysema, ct_density, ct_emphysema, barrier, tumour, structures), output in
    output_dir/runs/<run_name>/. surrogate: a Surrogate, or what Surrogate.load takes (a run folder, a checkpoint,
    an exported model file). rebuild=False: the lung's existing setup only (an error instead of eurelaps_lung
    rebuilding a missing or mismatching one: the evaluation on lungs whose setup is someone else's data).
    Only the prediction: the comparisons are main_evaluate.py's. Returns the summary."""
    fem_predict = require_eurelaps_lung()
    sur = surrogate if isinstance(surrogate, Surrogate) else Surrogate.load(surrogate, device, checkpoint)
    model = lung_model(config, kw.pop("model", None), kw.get("base_dir"))
    check_surrogate_model(sur, model)
    kw["overrides"] = list(kw.get("overrides") or []) + mesh_overrides(sur)
    if not rebuild:
        st = dict(kw.get("structures") or {}, **({"tumour": kw["tumour"]} if kw.get("tumour") else {}))
        pre = fem_predict.structure_overrides(st, model, kw.get("materials"))      # as configure puts them
        why = setup_change(config, pre + kw["overrides"], kw.get("base_dir"))
        if why:
            raise ValueError("%s: its setup would be rebuilt (%s); not with rebuild=False" % (config, why))
    cfg, how = fem_predict.configure(config, collapse=collapse, p0=p0, E=E, frames=frames, run_name=run_name,
                                     log_name=log_name, model=model, **kw)
    forward(cfg, sur)
    return fem_predict.finish(cfg, how)


def require_eurelaps_lung():
    """eurelaps_lung.predict, with configure / finish (split from its run 2026-12-15): an older eurelaps_lung is
    an error here, once, not one per lung."""
    from eurelaps_lung import predict as fem_predict
    missing = [f for f in ("configure", "finish", "mesh_mismatch") if not hasattr(fem_predict, f)]
    if missing:
        import eurelaps_lung
        raise ImportError("eurelaps_lung %s (%s) has no predict.%s: update lung_collapse (predict.configure / "
                          "finish, 2026-12-15) and reinstall it in this environment"
                          % (getattr(eurelaps_lung, "__version__", "?"), eurelaps_lung.__file__, ", ".join(missing)))
    return fem_predict


def lung_model(config, model=None, base_dir=None):
    """The eurelaps_lung model of a prediction (its predict.MODEL_PRESETS): `model` as given, or (None) the lung
    config's own (a lung prepared with the fraction model says so in its lung.json: the evaluation passes none).
    The GNN covers fast and fraction (data/static.require_supported)."""
    from eurelaps_lung import predict as fem_predict
    if model is None:
        from eurelaps_lung.config import load_config
        from ..data.static import model_of
        model = model_of(load_config(config, [], base_dir=base_dir))
    model = fem_predict.model_name(model)
    if model not in ("fast", "fraction"):
        raise ValueError("model %s: the surrogate covers eurelaps_lung's fast and fraction models only" % model)
    return model


def check_surrogate_model(surrogate, model):
    """A fraction prediction needs a surrogate that sees the trees (the stiffness features of spec v2): one without
    them would predict the lung alone. A surrogate with them on a fast lung sees zero stiffness (allowed: v2 on
    lungs without trees is the lung alone)."""
    if model == "fraction" and "stiffness" not in surrogate.spec.node:
        raise ValueError("model fraction: the surrogate has no stiffness features (features %s): it was trained "
                         "on the fast model" % surrogate.spec.id)


def setup_change(config, overrides, base_dir=None):
    """Why eurelaps_lung.predict.configure would build or rebuild the lung's setup (None: it uses it as it is)."""
    from eurelaps_lung import predict as fem_predict
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.structures import setup_mismatch
    cfg = load_config(config, list(overrides), base_dir=base_dir)
    if not (cfg.setup_dir / "problem.npz").is_file():
        return "no %s" % (cfg.setup_dir / "problem.npz")
    return setup_mismatch(cfg) or fem_predict.mesh_mismatch(cfg)


def mesh_overrides(surrogate):
    """The mesh of the training lungs (fem_setup.mesh_size_mm), last so that it wins: the network learnt on that
    resolution only. eurelaps_lung rebuilds a setup made at another size (predict.mesh_mismatch); with this, a lung
    already set up at the training size is used as it is (2026-12-15: karl04's config asks 3.5 mm, its campaign-v3
    setup and the training lungs are 10 mm)."""
    m = (surrogate.ranges or {}).get("mesh_size_mm")
    if isinstance(m, (int, float)):
        return ["fem_setup.mesh_size_mm=%g" % m]
    log.warning("training mesh size %s: not one value, the config's fem_setup.mesh_size_mm is used", m)
    return []
