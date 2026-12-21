"""The random config of a run (GNN_PLAN.md 4.2, 4.3): a pure function of (sampling law, generation seed, lung,
run seed). The run seed of a lung indexes a point of a scrambled Sobol sequence of that lung, so the first k
runs of every lung cover the load space evenly.

A draw becomes `--set` overrides of the lung's eurelaps_lung config (`overrides`), the same a user would give
`main_predict.py` (`predict_command`)."""

import json
import math
import warnings
import zlib
from dataclasses import asdict, dataclass

import numpy as np

POSITIONS = {"supine": (0.0, 1.0, 0.0), "prone": (0.0, -1.0, 0.0),
             "left_lateral": (1.0, 0.0, 0.0), "right_lateral": (-1.0, 0.0, 0.0)}    # = eurelaps_lung.config
DIMS = 9          # E, q0, class, cone angle, cone azimuth, tilt, turn, nu, cone base


@dataclass
class Draw:
    lung_id: str
    seed: int
    E_Pa: float
    q0: float
    e_ref: tuple
    e_col: tuple
    position: str          # supine | prone | lateral_up | lateral_down | cone (the class drawn)
    turn: str
    nu: float

    def to_dict(self):
        return asdict(self)


def lateral(side, up):
    """Gravity of the lateral position that puts the lung of `side` up (up=True) or down. x points to the
    patient's left (LPS): lying on the right side (gravity -x) puts the left lung up."""
    left_up = POSITIONS["right_lateral"]
    right_up = POSITIONS["left_lateral"]
    if side == "left":
        return left_up if up else right_up
    return right_up if up else left_up


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _cone(axis, angle_deg, azimuth):
    """A unit vector at `angle_deg` from `axis`, azimuth in [0, 2 pi)."""
    a = _unit(axis)
    t = _unit(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 0.0, 1.0]))
    b = np.cross(a, t)
    th = math.radians(angle_deg)
    return _unit(math.cos(th) * a + math.sin(th) * (math.cos(azimuth) * t + math.sin(azimuth) * b))


def _tilt_x(v, deg):
    """Rotation about the x axis (head up / down: Trendelenburg)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y, z = v
    return _unit((x, c * y - s * z, s * y + c * z))


def _pick(weights, u):
    """The key of `weights` whose cumulative share holds u: the keys' order decides the draws (the cache
    compares it, data/cache.py)."""
    keys = list(weights)
    acc = np.cumsum([weights[k] for k in keys])
    return keys[int(np.searchsorted(acc, u * acc[-1], side="right").clip(0, len(keys) - 1))]


def sobol_point(gen_seed, lung_id, seed):
    """The run seed's point of the lung's scrambled Sobol sequence, in [0, 1)^DIMS."""
    from scipy.stats import qmc
    scramble = zlib.crc32(("%d/%s" % (gen_seed, lung_id)).encode())
    s = qmc.Sobol(DIMS, scramble=True, seed=np.random.default_rng(scramble))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # one point at a time: the balance warning
        if seed:
            s.fast_forward(int(seed))
        return s.random(1)[0]


def draw(sampling, gen_seed, lung_id, side, seed):
    """sampling: config.SamplingConfig; side: the lung's side (lateral up / down)."""
    u = sobol_point(gen_seed, lung_id, seed)
    logu = lambda lo, hi, x: float(math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))))
    E = logu(*sampling.E_Pa, u[0])
    q0 = logu(*sampling.q0, u[1])
    ref = sampling.reference
    e_ref = POSITIONS[ref] if isinstance(ref, str) else tuple(_unit(ref))
    cls = _pick(sampling.collapse, u[2])
    if cls in ("supine", "prone"):
        e_col = POSITIONS[cls]
    elif cls in ("lateral_up", "lateral_down"):
        e_col = lateral(side, cls == "lateral_up")
    else:                                            # cone around supine or lateral up, then a head tilt
        base = POSITIONS["supine"] if u[8] < 0.5 else lateral(side, True)
        ang = math.degrees(math.acos(1.0 - u[3] * (1.0 - math.cos(math.radians(sampling.cone_deg)))))
        v = _cone(base, ang, 2.0 * math.pi * u[4])
        lo, hi = sampling.tilt_x_deg
        e_col = _tilt_x(v, lo + u[5] * (hi - lo))
    turn = _pick(sampling.turn, u[6])
    nu = float(sampling.nu) if not isinstance(sampling.nu, (list, tuple)) else \
        float(sampling.nu[0] + u[7] * (sampling.nu[1] - sampling.nu[0]))
    return Draw(lung_id, int(seed), E, q0, tuple(float(c) for c in e_ref), tuple(float(c) for c in e_col),
                cls, turn, nu)


def overrides(d):
    """--set items of a draw on the lung's eurelaps_lung config."""
    return ["physics.gravity=" + json.dumps(dict(reference=list(d.e_ref), collapse=list(d.e_col), turn=d.turn)),
            "physics.E_Pa=%r" % d.E_Pa,
            'physics.collapse={"q0": %r}' % d.q0,
            "physics.materials.parenchyma.nu=%r" % d.nu]


def predict_command(lung_folder, d, frames, extra=()):
    """The main_predict.py command (lung_collapse) that reproduces a run with the FEM by hand."""
    sets = " ".join("'%s'" % s for s in list(extra) + overrides(d))
    return ("python main_predict.py --config %s/lung.json --run gnn_%s_%d --frames %d --set %s"
            % (lung_folder, d.lung_id, d.seed, frames, sets))
