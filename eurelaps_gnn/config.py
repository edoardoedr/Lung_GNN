"""Configuration: JSON files read into dataclasses, with the conventions of eurelaps_lung.

    - unknown keys are errors; keys starting with "_" are comments;
    - "extends": "base.json" (relative to the file): deep merge, the child wins, lists are replaced; a "model" of
      another type replaces the parent's (its params belong to the other architecture);
    - overrides "section.key=value" (value parsed as JSON, else a string; list items by index:
      loss.terms.1.weight=0.3);
    - paths relative to the JSON file that names them (resolved by the stage that uses them: `Config.path`).

A stage config is a dataclass (TrainConfig, GenerateConfig, DatasetConfig); a component (model, loss,
metric) declares its own `Params` dataclass and gets the "params" dict of its spec (registry.py).
"""

import copy
import json
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path


# ------------------------------------------------------------------------------------------------
# raw JSON: extends, overrides
# ------------------------------------------------------------------------------------------------
def merge(base, child):
    """Deep merge of two dicts: the child wins; dicts merged, everything else (lists too) replaced."""
    out = copy.deepcopy(base)
    for k, v in child.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def extend(parent, child):
    """merge for "extends": as merge, but a top-level "model" whose type changes is taken whole from the child."""
    a, b = parent.get("model"), child.get("model")
    if isinstance(a, dict) and isinstance(b, dict) and "type" in b and b["type"] != a.get("type"):
        parent = {k: v for k, v in parent.items() if k != "model"}
    return merge(parent, child)


def read_json(path, _seen=()):
    """A JSON config with its "extends" chain resolved (the key is removed)."""
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError("extends: a cycle through %s" % path)
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("%s: a config is a JSON object" % path)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return extend(read_json(path.parent / parent, _seen + (path,)), raw)


def _parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def apply_overrides(raw, overrides):
    """overrides: ["a.b=1", "loss.terms.1.weight=0.3", 'data.sampler={"recent_runs": 10}']. Missing dict
    sections are created; a list is indexed by an integer key (the item must exist)."""
    for item in overrides or ():
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise ValueError("--set %s: expected key=value" % item)
        *parents, last = key.split(".")
        node = raw
        for k in parents:
            if isinstance(node, list):
                node = node[_index(node, k, item)]
                continue
            if node.get(k) is None:
                node[k] = {}
            node = node[k]
            if not isinstance(node, (dict, list)):
                raise ValueError("--set %s: '%s' is not a section of the config" % (item, k))
        if isinstance(node, list):
            node[_index(node, last, item)] = _parse_value(text)
        else:
            node[last] = _parse_value(text)
    return raw


def _index(lst, k, item):
    try:
        i = int(k)
    except ValueError:
        raise ValueError("--set %s: '%s' indexes a list: an integer" % (item, k)) from None
    if not -len(lst) <= i < len(lst):
        raise ValueError("--set %s: index %d out of a list of %d" % (item, i, len(lst)))
    return i


def strip_comments(raw):
    """raw without the "_" keys, recursively (dicts in lists too)."""
    if isinstance(raw, dict):
        return {k: strip_comments(v) for k, v in raw.items() if not k.startswith("_")}
    if isinstance(raw, list):
        return [strip_comments(v) for v in raw]
    return raw


# ------------------------------------------------------------------------------------------------
# dataclasses from dicts
# ------------------------------------------------------------------------------------------------
def build(cls, raw, name):
    """A dataclass from its JSON dict: nested dataclass fields recursively, unknown keys rejected,
    missing required keys reported with their path. Fields typed `dict` / `list` / `Any` stay raw."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("'%s' must be a section {...}" % name)
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls) if f.init}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError("unknown key(s) in '%s': %s (known: %s)" % (name, ", ".join(unknown), ", ".join(sorted(known))))
    kw = {}
    for f in fields(cls):
        if not f.init:
            continue
        sub = "%s.%s" % (name, f.name) if name else f.name
        if f.name not in raw:
            if f.default is MISSING and f.default_factory is MISSING:
                raise ValueError("'%s' is required" % sub)
            continue
        t = _dataclass_of(hints.get(f.name))
        v = raw[f.name]
        kw[f.name] = build(t, v, sub) if t is not None and (v is None or isinstance(v, dict)) else v
    try:
        return cls(**kw)
    except (TypeError, ValueError) as e:
        raise ValueError("'%s': %s" % (name or cls.__name__, e)) from None


def _dataclass_of(t):
    """The dataclass of a field type (X, X | None, Optional[X]), else None."""
    if t is None:
        return None
    if is_dataclass(t):
        return t
    args = [a for a in typing.get_args(t) if a is not type(None)]
    if len(args) == 1 and is_dataclass(args[0]):
        return args[0]
    return None


def to_dict(obj):
    """A config dataclass back to a JSON-able dict (Paths as strings)."""
    if is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj) if f.init}
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def resolve(base, p):
    """A path of a config: relative to `base` (the folder of the JSON file), absolute as given, None kept."""
    if p is None:
        return None
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (Path(base) / p).resolve()


def load(cls, source, overrides=None, base_dir=None):
    """(config dataclass, raw dict after extends + overrides, base folder). source: a JSON file or a dict
    (relative paths then from base_dir, default the current folder)."""
    if isinstance(source, dict):
        raw, base = copy.deepcopy(source), Path(base_dir or ".").resolve()
    else:
        raw, base = read_json(source), Path(base_dir).resolve() if base_dir else Path(source).resolve().parent
    raw = apply_overrides(raw, overrides)
    cfg = build(cls, raw, "")
    if hasattr(cfg, "base_dir"):
        cfg.base_dir = base
    return cfg, raw, base


# ------------------------------------------------------------------------------------------------
# stage configs
# ------------------------------------------------------------------------------------------------
@dataclass
class SamplingConfig:
    """The law of the random loads of a run (GNN_PLAN.md 4.3). Fixed boxes, independent of the cohort's
    rules (3.2). E at the lung config's tissue density (200 kg/m3): s_g = rho g L / E."""
    E_Pa: list = field(default_factory=lambda: [160.0, 16000.0])        # log-uniform (the fit bounds)
    q0: list = field(default_factory=lambda: [0.1, 1.5])                # log-uniform, p0 / E [decide]
    reference: str = "supine"                                           # position of the CT
    collapse: dict = field(default_factory=lambda: {"supine": 0.5, "lateral_up": 0.3, "cone": 0.2})
    cone_deg: float = 30.0                                              # "cone": around supine or lateral_up
    tilt_x_deg: list = field(default_factory=lambda: [-20.0, 20.0])     # Trendelenburg, "cone" class only
    # turned with the lung inflated, then collapsed (eurelaps_lung's model); "collapsing" (gravity turned while
    # collapsing, its model before 2026-12-02) is not part of the data (user, 2026-12-14)
    turn: dict = field(default_factory=lambda: {"inflated": 1.0})
    nu: typing.Any = 0.30                                               # a number, or [lo, hi] uniform

    def __post_init__(self):
        for k in ("E_Pa", "q0"):
            v = getattr(self, k)
            if len(v) != 2 or not 0 < v[0] <= v[1]:
                raise ValueError("sampling.%s: [lo, hi] with 0 < lo <= hi" % k)
        bad = set(self.collapse) - {"supine", "prone", "lateral_up", "lateral_down", "cone"}
        if bad or not self.collapse or abs(sum(self.collapse.values()) - 1) > 1e-9:
            raise ValueError("sampling.collapse: weights of supine, prone, lateral_up, lateral_down, cone, sum 1")
        if set(self.turn) - {"inflated", "collapsing"} or abs(sum(self.turn.values()) - 1) > 1e-9:
            raise ValueError("sampling.turn: weights of inflated, collapsing, sum 1")


@dataclass
class GenerateConfig:
    """What a run is (the generation law: changing it needs a new cache generation, GNN_PLAN.md 4.4)."""
    frames: int = 10                    # load ramp lam = k / frames, k = 1..frames, each a sample
    max_solve_s: float = 60.0           # solver.max_solve_s of every frame
    seed: int = 0                       # with the lung id and the run seed: the Sobol scrambling
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    lung_overrides: list = field(default_factory=list)   # --set items on every lung.json (e.g. solver.device=cuda)
    base_dir: Path = field(default=None, init=False, compare=False)

    def __post_init__(self):
        if self.frames < 1:
            raise ValueError("frames >= 1")


@dataclass
class SplitConfig:
    by: str = "patient"                 # the two lungs of a CT always together (GNN_PLAN.md 9)
    val_fraction: float = 0.15
    stratify: list = field(default_factory=lambda: ["dataset", "side"])
    hold_out_dataset: str | None = None  # leave-one-dataset-out: this dataset is the validation set
    seed: int = 0
    train_patients: int | None = None   # learning curve: the first k training patients of a fixed order (nested)
    val_from: str | None = None         # an earlier run's split.json: its validation patients, exactly; the rest train

    def __post_init__(self):
        if self.by != "patient":
            raise ValueError("split.by: only 'patient' (a lung split would put both lungs of a CT on both sides)")
        if self.train_patients is not None and self.train_patients < 1:
            raise ValueError("split.train_patients: >= 1 or null (all)")
        if self.val_from is not None and self.hold_out_dataset is not None:
            raise ValueError("split.val_from and split.hold_out_dataset: one or the other")


@dataclass
class CacheConfig:
    dir: str = "cache"
    generation: str = "gen_v1"
    until: float | None = None          # source "cache": only the runs finished before this time (unix s)
    max_runs_per_lung: int | None = None  # ... or only the first k runs of each lung
    freeze: bool = False                # source "cache": the runs eligible at the start are the training's to its end
                                        # (<run>/frames.json; false: the runs finished meanwhile enter at each epoch)
    frames_from: str | None = None      # a frames.json (a frozen run's, or scripts/freeze_frames.py's): exactly its
                                        # training runs and validation frames (implies freeze)

    def __post_init__(self):
        if self.frames_from is not None and (self.until is not None or self.max_runs_per_lung is not None):
            raise ValueError("cache.frames_from: the file decides the runs (no until / max_runs_per_lung)")

    @property
    def frozen(self):
        return self.freeze or self.frames_from is not None


@dataclass
class PoolConfig:
    config: str = "../generate.json"    # the GenerateConfig (relative to the training config)
    workers: int = 2
    device: str | None = None           # solver.device of the workers (null: the FEM's standard)
    python: str | None = None           # interpreter of the workers (null: this one)
    solver_cache: int = 4               # solvers kept per worker (one per lung)
    val_runs_per_lung: int = 10
    target_runs_per_lung: int | None = 200
    threads: int | None = None          # torch threads per worker (null: available CPUs / workers)


@dataclass
class WarmupConfig:
    runs_per_lung: int = 5
    timeout_s: float | None = None      # null: wait as long as it takes


@dataclass
class SamplerConfig:
    recent_fraction: float = 0.7
    recent_runs: int = 20
    keep: list = field(default_factory=lambda: ["ok", "failed"])
    max_wall_penetration_mm: float | None = None
    min_J_margin: float | None = None   # reject frames with J_min < phi + margin


@dataclass
class AugmentConfig:
    mirror: bool = False                # an ablation (GNN_PLAN.md 3.3, 12.3)


@dataclass
class DataConfig:
    source: str = "online"              # online | cache | loads (GNN_PLAN.md 5b.5)
    lungs: list = field(default_factory=list)      # folders (globs) of prepared lungs
    exclude: list = field(default_factory=list)    # lung ids
    split: SplitConfig = field(default_factory=SplitConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    generate: PoolConfig = field(default_factory=PoolConfig)
    warmup: WarmupConfig = field(default_factory=WarmupConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    steps_per_epoch: int = 2000
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    batch_graphs: int = 16
    loader_workers: int = 4
    curriculum: dict | None = None      # source "loads": {"lam": {"from": 0.2, "to": 1.0, "epochs": [0, 50]}}
    normaliser_frames: int = 2000       # frames used to fit the normalisation statistics
    residual_device_cache: int | None = 256   # physics residuals kept on the GPU (LRU, ~32 MB each); the rest in RAM
    residual_cache: int | None = None   # physics residuals kept in RAM (LRU; null: all; a rebuild ~1 s at 10 mm)
    static_cache: int | None = 256      # lungs kept per process, each loader worker its own (LRU; 3.5 mm ~8 MB each)
    residual_ram_fraction: float | None = 0.5   # refuse a training whose residuals would take more of the RAM limit (null: no check)

    def __post_init__(self):
        if self.source not in ("online", "cache", "loads"):
            raise ValueError("data.source: online | cache | loads")
        if self.cache.frozen and self.source != "cache":
            raise ValueError("data.cache.freeze / frames_from: only with data.source \"cache\"")
        if self.residual_ram_fraction is not None and not 0 < self.residual_ram_fraction <= 1:
            raise ValueError("data.residual_ram_fraction: in (0, 1], or null (no check)")


@dataclass
class FeaturesConfig:
    version: int = 1


@dataclass
class OptimConfig:
    type: str = "adam"
    lr: float = 1e-4
    lr_final: float = 1e-6              # exponential decay over the epochs
    epochs: int = 200
    clip: float | None = 1.0
    weight_decay: float = 0.0
    params: dict = field(default_factory=dict)   # extra constructor arguments of the optimiser


@dataclass
class ValidateConfig:
    every_epochs: int = 1
    metrics: list = field(default_factory=lambda: ["nodal_error", "collapse_percent_error", "admissibility"])
    max_samples: int | None = None      # null: the whole fixed validation set


@dataclass
class CheckpointConfig:
    keep: list = field(default_factory=lambda: ["last", "best"])
    best_by: str = "val/nodal_error_mean"


@dataclass
class TrainConfig:
    output_dir: str = "runs"
    run_name: str = "run"
    device: str | None = None           # null: cuda > mps > cpu
    threads: int | None = None          # CPU threads of the training process (null: available CPUs / 4)
    dtype: str = "float32"
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: dict = field(default_factory=lambda: {"type": "mgn_torch", "params": {}})
    loss: dict = field(default_factory=lambda: {"terms": [{"type": "data_mse", "weight": 1.0}]})
    optim: OptimConfig = field(default_factory=OptimConfig)
    validate: ValidateConfig = field(default_factory=ValidateConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    base_dir: Path = field(default=None, init=False, compare=False)

    def path(self, p):
        return resolve(self.base_dir, p)

    @property
    def run_dir(self):
        return self.path(self.output_dir) / self.run_name

    def __post_init__(self):
        if not self.run_name or "/" in self.run_name:
            raise ValueError("run_name: a plain folder name")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype: float32 | float64")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads: >= 1 or null")


@dataclass
class RealConfig:
    """against "real": each test lung with a real collapsed lung (inputs.collapsed) is predicted as main_predict.py
    does and compared with it (eurelaps_lung's target errors: ASSD, mean, p95; GNN_PLAN.md 12.2)."""
    collapse: typing.Any = "target"     # "target" (the real lung's collapse %), a %, or null (with from_fit: its q0)
    params: str | None = None           # E rule file (main_calibrate.py); null: eurelaps_lung's rules.json
    from_fit: str | None = None         # E (and q0 with collapse null) of the lung's fit run output_dir/runs/<from_fit>
    overrides: list = field(default_factory=list)  # eurelaps_lung --set items (e.g. physics.gravity)
    run_name: str | None = None         # the predictions: output_dir/runs/<run_name> (null: gnn_<name>_<run>)
    fem_runs: list = field(default_factory=list)   # FEM runs already there (output_dir/runs/<r>/summary.json): their
                                                   # errors against the real lung beside the network's (no solve)

    def __post_init__(self):
        if not (self.collapse is None or self.collapse == "target" or isinstance(self.collapse, (int, float))):
            raise ValueError("real.collapse: \"target\", a percentage or null")
        if self.params is not None and self.from_fit is not None:
            raise ValueError("real: params or from_fit, not both")
        if self.collapse is None and self.from_fit is None:
            raise ValueError("real.collapse null needs real.from_fit (its q0)")


@dataclass
class EvaluateConfig:
    """main_evaluate.py: trained surrogates on lungs never trained on, e.g. the HD and CZ cohort. against "fem": the
    FEM frames of their runs (drawn by the training's law in a cache generation of their own; GNN_PLAN.md 12.1);
    against "real": their real collapsed lungs (RealConfig; 12.2); against "split": each run on its own split's FEM
    frames (split: val = its held-out patients; lungs and cache are the run's own, `lungs` / `cache` unused)."""
    against: str = "fem"                           # fem | real | split
    split: str = "val"                             # against split: val | train
    real: RealConfig = field(default_factory=RealConfig)
    runs: list = field(default_factory=list)       # training run folders (globs): each its checkpoint, features
    checkpoint: str = "best"                       # best | last
    name: str = "test"                             # results: <run>/eval/<name>/ and <output_dir>/<name>/
    output_dir: str | None = None                  # the comparison of the runs (null: no comparison files)
    lungs: list = field(default_factory=list)      # globs of prepared test lungs
    exclude: list = field(default_factory=list)    # lung ids
    groups: dict = field(default_factory=dict)     # group -> lung-id globs (fnmatch): tables per group
    cache: CacheConfig = field(default_factory=CacheConfig)   # dir, generation; max_runs_per_lung: first k seeds
    generate: str = "../generate.json"             # the settings of that generation (relative to this file)
    max_frames: int | None = None                  # null: every frame
    metrics: list = field(default_factory=lambda: ["collapse_percent_error", "admissibility"])
    device: str | None = None                      # null: cuda > mps > cpu
    threads: int | None = None                     # null: available CPUs / 4
    batch_graphs: int = 16
    loader_workers: int = 4
    allow_training_patients: bool = False          # a test lung of a run's training patient is an error
    seed: int = 0                                  # the max_frames subset
    frames: str | None = None                      # against split val: every run on the validation frames of this
                                                   # frames.json (null: each run's own)
    base_dir: Path = field(default=None, init=False, compare=False)

    def path(self, p):
        return resolve(self.base_dir, p)

    def __post_init__(self):
        if self.against not in ("fem", "real", "split"):
            raise ValueError("against: fem | real | split")
        if self.split not in ("val", "train"):
            raise ValueError("split: val | train")
        if self.checkpoint not in ("best", "last"):
            raise ValueError("checkpoint: best | last")
        if self.frames is not None and (self.against, self.split) != ("split", "val"):
            raise ValueError("frames: only against split, split val")
        if self.cache.frozen:
            raise ValueError("cache.freeze / frames_from: of a training (here: frames)")
        if not self.name or "/" in self.name:
            raise ValueError("name: a plain folder name")
        if isinstance(self.groups, dict):
            self.groups = {g: v for g, v in self.groups.items() if not g.startswith("_")}
        if not isinstance(self.groups, dict) or not all(isinstance(v, list) for v in self.groups.values()):
            raise ValueError("groups: {group: [lung-id globs]}")
        if self.threads is not None and self.threads < 1:
            raise ValueError("threads: >= 1 or null")


@dataclass
class LungSource:
    """One group of lungs to prepare from eurelaps_lung configs (kind "eurelaps_configs")."""
    configs: list = field(default_factory=list)    # globs of eurelaps_lung JSON configs
    overrides: list = field(default_factory=list)  # --set items; "{patient}" is replaced by the config's patient
    side: str | None = None                        # left | right; null: from the geometry (hilum medial)
    steps: list = field(default_factory=lambda: ["ct", "geometry", "hilum", "fem_setup"])  # run if problem.npz is missing


@dataclass
class SurfacesConfig:
    """kind "surfaces": public CTs, one folder of segmented surfaces (lobes, trees) per patient; two lungs each,
    the lung surface = union of its lobes (prepare/surfaces.py)."""
    root: str = ""                                 # folder of the patient folders
    patients: list = field(default_factory=lambda: ["*"])   # globs of patient folder names in root
    ct: str | None = None                          # the CT, "{patient}" replaced (the ct step: density, LAA%)
    sides: list = field(default_factory=lambda: ["left", "right"])
    lobes: dict = field(default_factory=lambda: {
        "left": ["lung_upper_lobe_left.vtk", "lung_lower_lobe_left.vtk"],
        "right": ["lung_upper_lobe_right.vtk", "lung_middle_lobe_right.vtk", "lung_lower_lobe_right.vtk"]})
    structures: dict = field(default_factory=lambda: {
        "airways": "lung_airways.vtk", "arteries": "lung_arteries.vtk", "veins": "lung_veins.vtk"})
    template: str = ""                             # eurelaps_lung config: lung_collapse configs/templates/new_patient.json
    overrides: list = field(default_factory=list)  # --set on it; "{patient}", "{side}" replaced
    setups_dir: str = ""                           # <setups_dir>/<lung_id>/: merged surface, config, FEM setup
    steps: list = field(default_factory=lambda: ["ct", "geometry", "hilum", "fem_setup"])  # if problem.npz is missing
    merge_spacing_mm: float = 1.0                  # grid of the lobe union
    merge_closing_mm: float = 5.0                  # closing radius: the gaps along the fissures
    merge_closing_retry_mm: list = field(default_factory=lambda: [3.0])  # tried in turn when the geometry step
                                                   # refuses the union (ACVD / Netgen, 2026-12-14: neither 3 nor 5 mm
                                                   # meshes every public lung)
    merge_sigma_vox: float = 1.0                   # Gaussian smoothing of the union before the isosurface [voxels]

    def __post_init__(self):
        if not self.root or not self.template or not self.setups_dir:
            raise ValueError("surfaces: root, template and setups_dir are required")
        for side in self.sides:
            if side not in ("left", "right") or not self.lobes.get(side):
                raise ValueError("surfaces.sides: left | right, each with its lobes")
        tries = [self.merge_closing_mm] + list(self.merge_closing_retry_mm)
        if any(not isinstance(c, (int, float)) or c <= 0 for c in tries) or len(set(tries)) < len(tries):
            raise ValueError("surfaces.merge_closing_mm / merge_closing_retry_mm: distinct radii > 0 [mm]")


@dataclass
class DatasetConfig:
    """main_prepare.py: one dataset of lungs -> prepared lung folders."""
    name: str = "dataset"
    kind: str = "eurelaps_configs"      # eurelaps_configs (the cohort) | surfaces (public CTs: lobes + trees)
    sources: list = field(default_factory=list)    # of LungSource dicts (kind eurelaps_configs)
    surfaces: SurfacesConfig | None = None         # kind surfaces
    output_dir: str = "lungs"           # lungs/<lung_id>/
    sign_check: bool = True             # one solve per lung (the sign and "a solve converges")
    tags: dict = field(default_factory=dict)       # tag -> lung or patient ids: written in prepare_report.json
    model: str = "fast"                 # eurelaps_lung model: fast (the lung alone) | fraction (the trees as a per-tet
                                        # stiffness, its preset: 3.5 mm, x100; inputs.<tree> = the trees' files)
    variant: str = ""                   # appended to the lung ids ("<name>_<patient>[_<side>]_<variant>") and to the
                                        # prepare's folder, not to patient_id / dataset: variants of a patient (other
                                        # trees, ...) are other lungs of the same patient (same split)
    base_dir: Path = field(default=None, init=False, compare=False)

    def path(self, p):
        return resolve(self.base_dir, p)

    def lung_id(self, *parts):
        """The id of a lung: the dataset's name, the parts (patient, side), the variant."""
        return "_".join([self.name] + list(parts) + ([self.variant] if self.variant else []))

    @property
    def run_name(self):
        """The prepare's folder name under <output_dir>/_prepare/."""
        return self.name + ("_" + self.variant if self.variant else "")

    def tags_of(self, lung_id, patient):
        """The tags of a lung (its id or its patient's in the tag's list), sorted."""
        return sorted(t for t, ids in self.tags.items() if lung_id in ids or patient in ids)

    def __post_init__(self):
        if self.kind not in ("eurelaps_configs", "surfaces"):
            raise ValueError("kind: eurelaps_configs | surfaces")
        if self.model not in ("fast", "fraction"):
            raise ValueError("model: fast | fraction (the conforming model is not covered by the GNN)")
        if not isinstance(self.variant, str) or not all(c.isalnum() or c in "-." for c in self.variant):
            raise ValueError("variant: letters, digits, '-' or '.' (it goes into the lung ids)")
        if isinstance(self.tags, dict):                # "_" keys are comments, as everywhere
            self.tags = {t: ids for t, ids in self.tags.items() if not t.startswith("_")}
        if not isinstance(self.tags, dict) or not all(
                isinstance(t, str) and isinstance(ids, list) and all(isinstance(i, str) for i in ids)
                for t, ids in self.tags.items()):
            raise ValueError("tags: {tag: [lung or patient ids]}")
        if isinstance(self.surfaces, dict):
            self.surfaces = build(SurfacesConfig, self.surfaces, "surfaces")
        if (self.kind == "surfaces") != (self.surfaces is not None):
            raise ValueError("surfaces: given with kind surfaces, and only then")
        self.sources = [s if isinstance(s, LungSource) else build(LungSource, s, "sources.%d" % i)
                        for i, s in enumerate(self.sources)]
