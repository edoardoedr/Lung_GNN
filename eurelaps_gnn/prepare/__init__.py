"""prepare: a lung -> a prepared lung folder (GNN_PLAN.md 3.1, 15.7). Dataset kinds: eurelaps_configs (one
eurelaps_lung config per lung: the cohort), surfaces (lobe and tree surfaces + CT per patient: surfaces.py)

    <lungs>/<lung_id>/lung.json            its eurelaps_lung config (absolute data_dir / output_dir; the FEM
                                           setup stays in that output_dir), never edited afterwards
    <lungs>/<lung_id>/static.npz           the graph and geometry (prepare/static.py)
    <lungs>/<lung_id>/prepare_report.json  checks, ids, versions, hashes
"""

import glob
import json
import logging
import os
import time
from pathlib import Path


from ..versions import fem_versions, file_hash
from .static import build_static, write_static

log = logging.getLogger(__name__)


def lung_paths(folder):
    folder = Path(folder)
    return dict(config=folder / "lung.json", static=folder / "static.npz", report=folder / "prepare_report.json")


def barrier_phi(cfg):
    b = cfg.physics.barrier
    return 0.0 if b is None else float(b["phi"])


def sign_and_check(cfg, problem):
    """The torch core's sign and a converged solve (eurelaps_lung.fem.fit.sign_check)."""
    from eurelaps_lung.fem.fit import make_solver, sign_check
    solver = make_solver(cfg, problem)
    t0 = time.time()
    sign = sign_check(solver, problem, cfg.fit.sign_check_q, cfg.physics.nu.value)
    return sign, dict(sign_check_s=round(time.time() - t0, 2), sign_check_q=cfg.fit.sign_check_q)


class StepFailed(RuntimeError):
    """An eurelaps_lung step failed: which one, and its error in one line."""

    def __init__(self, step, message):
        super().__init__("%s: %s" % (step, message))
        self.step = step


def run_steps_one_by_one(cfg, steps):
    """eurelaps_lung's run_steps one step at a time, in its order: a failed step raises StepFailed (run_steps,
    its CLI, logs the traceback and calls sys.exit(1): here one lung fails, not the dataset)."""
    from eurelaps_lung.runner import STEPS, run_steps
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        raise ValueError("unknown eurelaps_lung step(s): %s (available: %s)" % (", ".join(unknown), ", ".join(STEPS)))
    for step in [s for s in STEPS if s in steps]:
        try:
            run_steps(cfg, [step])
        except SystemExit as e:
            cause = e.__context__                   # the step's exception (sys.exit is called in its except)
            if cause is None:
                raise StepFailed(step, "exit %s" % e.code) from None
            text = str(cause).strip()
            raise StepFailed(step, "%s: %s" % (type(cause).__name__, text.splitlines()[0] if text else "")) from None


class Progress:
    """The progress of a prepare: one line per lung on the console (logger eurelaps_gnn.progress, what a brief
    console shows) and in <run_dir>/progress.tsv; the totals, the lung being prepared and the ETA in
    <run_dir>/progress.json (scripts/prepare_status.py reads them from another terminal)."""
    COLUMNS = ("time", "lung_id", "status", "step", "seconds", "nodes", "rho", "phi", "error")

    def __init__(self, name, n_lungs, run_dir=None):
        self.log = logging.getLogger("eurelaps_gnn.progress")
        self.name, self.total, self.dir = name, n_lungs, None if run_dir is None else Path(run_dir)
        self.t0, self.t_lung, self.current = time.time(), None, None
        self.done = self.ok = self.failed = 0
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "progress.tsv").write_text("\t".join(self.COLUMNS) + "\n")
        self._json()
        self.log.info("%s: %d lungs to prepare", name, n_lungs)

    def eta_s(self):
        return None if not self.done else (time.time() - self.t0) / self.done * (self.total - self.done)

    def _json(self, finished=False):
        if self.dir is None:
            return
        now = time.time()
        state = dict(dataset=self.name, total=self.total, done=self.done, ok=self.ok, failed=self.failed,
                     current=self.current, current_since=None if self.current is None else time.strftime(
                         "%Y-%m-%d %H:%M:%S", time.localtime(self.t_lung)),
                     started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)),
                     updated=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), updated_unix=now,
                     elapsed_s=round(now - self.t0), eta_s=None if self.eta_s() is None else round(self.eta_s()),
                     finished=finished, pid=os.getpid())
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.dir / "progress.json")

    def begin(self, lung_id):
        self.current, self.t_lung = lung_id, time.time()
        self._json()

    def end(self, lung_id, report=None, error=None):
        dt = time.time() - (self.t_lung or time.time())
        self.done += 1
        if error is None:
            self.ok += 1
            r = report or {}
            row = dict(status="ok", step="", nodes=r.get("nodes"), rho=r.get("ct_density"), phi=r.get("phi"), error="")
            what = "ok      %4s nodes  rho %3s  phi %5s" % (
                r.get("nodes", "-"), "-" if r.get("ct_density") is None else "%.0f" % r["ct_density"],
                "-" if r.get("phi") is None else "%.3f" % r["phi"])
        else:
            self.failed += 1
            step = getattr(error, "step", "prepare")
            msg = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
            row = dict(status="failed", step=step, nodes=None, rho=None, phi=None, error=msg)
            what = "FAILED  %s" % msg[:150]
        eta = self.eta_s()
        line = "[%*d/%d] %-42s %s  (%.0f s)  | ok %d, failed %d, ETA %s" % (
            len(str(self.total)), self.done, self.total, lung_id, what, dt, self.ok, self.failed, hms(eta))
        (self.log.info if error is None else self.log.warning)(line)
        if self.dir is not None:
            row.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), lung_id=lung_id, seconds="%.0f" % dt)
            with open(self.dir / "progress.tsv", "a") as f:
                f.write("\t".join("" if row[c] is None else str(row[c]).replace("\t", " ") for c in self.COLUMNS)
                        + "\n")
        self.current = None
        self._json()

    def finish(self):
        self._json(finished=True)
        self.log.info("%s: done in %s: %d prepared, %d failed%s", self.name, hms(time.time() - self.t0), self.ok,
                      self.failed, "" if self.dir is None else " (%s)" % (self.dir / "progress.tsv"))


def hms(s):
    if s is None:
        return "-"
    s = int(round(s))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def prepare_lung(eurelaps_config, overrides, folder, meta, steps=(), do_sign_check=True, extra=None):
    """One lung: run the missing eurelaps_lung steps, write lung.json, static.npz, prepare_report.json.
    meta: lung_id, patient_id, dataset, scanner, side (None: from the geometry); extra: more report items."""
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.problem import CollapseProblem

    from ..data.static import require_fast
    cfg = require_fast(load_config(eurelaps_config, overrides), meta["lung_id"])
    if not (cfg.setup_dir / "problem.npz").is_file():
        if not steps:
            raise FileNotFoundError("%s: no problem.npz and no steps to build it" % cfg.setup_dir)
        log.info("%s: running eurelaps_lung steps %s", meta["lung_id"], list(steps))
        run_steps_one_by_one(cfg, list(steps))
        cfg = load_config(eurelaps_config, overrides)             # the ct values, now measured
    problem = CollapseProblem.load(cfg.setup_dir / "problem.npz")
    if not problem.has_wall_field:
        raise ValueError("%s: problem.npz has no wall field (the GNN's features and physics need it)" % meta["lung_id"])
    paths = lung_paths(folder)
    folder.mkdir(parents=True, exist_ok=True)
    raw = dict(cfg.raw)
    raw.update(steps=[], run_name="gnn")                         # data_dir / output_dir are absolute in cfg.raw
    paths["config"].write_text(json.dumps(raw, indent=2))
    sign, report = (1.0, dict(sign_check="skipped"))
    if do_sign_check:
        sign, report = sign_and_check(cfg, problem)
    arrays = build_static(cfg, problem, barrier_phi(cfg), sign, meta)
    write_static(paths["static"], arrays)
    info = json.loads(str(arrays["info"]))
    ntype = arrays["node_type"]
    report.update(info, nodes=int(len(arrays["pos"])), tets=int(len(arrays["tets"])),
                  surface_triangles=int(len(arrays["tris"])), clamped_triangles=int(arrays["clamped_tri"].sum()),
                  clamped_nodes=int((ntype == 2).sum()), wall_grid=list(problem.wall_grid.shape),
                  ct_density=cfg.physics.ct_density, emphysema=cfg.physics.emphysema,
                  ct_emphysema=cfg.physics.ct_emphysema, setup_dir=str(cfg.setup_dir),
                  hashes=dict(lung_json=file_hash(paths["config"]), problem=file_hash(cfg.setup_dir / "problem.npz")),
                  versions=fem_versions(), source_config=str(eurelaps_config), overrides=list(overrides),
                  prepared=time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {}))
    paths["report"].write_text(json.dumps(report, indent=2))
    log.info("%s: %d nodes, %d tets, side %s, phi %.3f -> %s", meta["lung_id"], report["nodes"], report["tets"],
             info["side"], info["phi"], folder)
    return report


def run(ds, only=None, run_dir=None):
    """main_prepare.py: every lung of a DatasetConfig (only: lung or patient ids); run_dir: where the progress
    files go (Progress)."""
    if ds.kind == "surfaces":
        from .surfaces import run as run_surfaces
        done, failed = run_surfaces(ds, only, prepare_lung, run_dir)
    else:
        done, failed = run_configs(ds, only, run_dir)
    log.info("prepared %d lungs, %d failed%s", len(done), len(failed),
             "".join("\n  %s: %s" % (x["lung_id"], x["error"]) for x in failed))
    return done, failed


def run_configs(ds, only, run_dir=None):
    """kind "eurelaps_configs": one lung per eurelaps_lung config."""
    out = ds.path(ds.output_dir)
    items = []
    for src in ds.sources:
        files = sorted({f for pat in src.configs for f in glob.glob(str(ds.path(pat)))})
        if not files:
            log.warning("no config matches %s", src.configs)
        for f in files:
            patient = json.loads(Path(f).read_text())["patient"]
            lung_id = "%s_%s" % (ds.name, patient)
            if not only or lung_id in only or patient in only:
                items.append((src, f, patient, lung_id))
    progress = Progress(ds.name, len(items), run_dir)
    done, failed = [], []
    for src, f, patient, lung_id in items:
        progress.begin(lung_id)
        meta = dict(lung_id=lung_id, patient_id="%s/%s" % (ds.name, patient), dataset=ds.name,
                    scanner=None, side=src.side)
        ov = [o.replace("{patient}", patient) for o in src.overrides]
        try:
            done.append(prepare_lung(f, ov, out / lung_id, meta, src.steps, ds.sign_check))
            progress.end(lung_id, done[-1])
        except Exception as e:                                    # one bad lung does not stop the dataset
            log.exception("%s failed", lung_id)
            failed.append(dict(lung_id=lung_id, step=getattr(e, "step", "prepare"), error=str(e)))
            progress.end(lung_id, error=e)
    progress.finish()
    return done, failed
