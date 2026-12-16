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


from ..runner import available_cpus
from ..versions import fem_versions, file_hash
from .static import build_static, write_static

log = logging.getLogger(__name__)


def lung_paths(folder):
    folder = Path(folder)
    return dict(config=folder / "lung.json", static=folder / "static.npz", report=folder / "prepare_report.json")


TREES = ("airways", "arteries", "veins")


def model_overrides(model, trees):
    """The --set items of an eurelaps_lung model (DatasetConfig.model), before the dataset's own: [] for fast;
    for fraction the trees as inputs.<tree> (trees: {tree: file}, relative to the config's data_dir or absolute)
    and eurelaps_lung's preset (predict.structure_overrides: the trees' material, the representation, the mesh
    size), so that the physics is the one eurelaps_lung predicts with."""
    if model == "fast":
        return []
    missing = [t for t in TREES if not (trees or {}).get(t)]
    if missing:
        raise ValueError("model %s needs the three trees; missing: %s" % (model, ", ".join(missing)))
    from eurelaps_lung.predict import structure_overrides
    return ["inputs.%s=%s" % (t, trees[t]) for t in TREES] + structure_overrides(model=model)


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
    console shows) and in <run_dir>/progress.tsv; the totals, the lungs being prepared and the ETA in
    <run_dir>/progress.json (scripts/prepare_status.py reads them from another terminal)."""
    COLUMNS = ("time", "lung_id", "status", "step", "seconds", "nodes", "rho", "phi", "error")

    def __init__(self, name, n_lungs, run_dir=None, workers=1):
        self.log = logging.getLogger("eurelaps_gnn.progress")
        self.name, self.total, self.dir = name, n_lungs, None if run_dir is None else Path(run_dir)
        self.workers, self.t0, self.running = workers, time.time(), {}
        self.done = self.ok = self.failed = 0
        if self.dir is not None:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "progress.tsv").write_text("\t".join(self.COLUMNS) + "\n")
        self._json()
        self.log.info("%s: %d lungs to prepare%s", name, n_lungs, ", %d at a time" % workers if workers > 1 else "")

    def eta_s(self):
        return None if not self.done else (time.time() - self.t0) / self.done * (self.total - self.done)

    def _json(self, finished=False):
        if self.dir is None:
            return
        now = time.time()
        stamp = lambda s: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s))
        state = dict(dataset=self.name, total=self.total, done=self.done, ok=self.ok, failed=self.failed,
                     running=[dict(lung_id=k, since=stamp(v)) for k, v in self.running.items()],
                     workers=self.workers, started=stamp(self.t0), updated=stamp(now), updated_unix=now,
                     elapsed_s=round(now - self.t0), eta_s=None if self.eta_s() is None else round(self.eta_s()),
                     finished=finished, pid=os.getpid())
        tmp = self.dir / "progress.json.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.dir / "progress.json")

    def begin(self, lung_id):
        self.running[lung_id] = time.time()
        self._json()

    def end(self, lung_id, report=None, error=None, step=None):
        """report: the lung's prepare report; or error: its message (one line) and step: where it failed."""
        dt = time.time() - self.running.pop(lung_id, time.time())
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
            row = dict(status="failed", step=step or "prepare", nodes=None, rho=None, phi=None, error=error)
            what = "FAILED  %s" % error[:150]
        line = "[%*d/%d] %-42s %s  (%.0f s)  | ok %d, failed %d, ETA %s" % (
            len(str(self.total)), self.done, self.total, lung_id, what, dt, self.ok, self.failed, hms(self.eta_s()))
        (self.log.info if error is None else self.log.warning)(line)
        if self.dir is not None:
            row.update(time=time.strftime("%Y-%m-%d %H:%M:%S"), lung_id=lung_id, seconds="%.0f" % dt)
            with open(self.dir / "progress.tsv", "a") as f:
                f.write("\t".join("" if row[c] is None else str(row[c]).replace("\t", " ") for c in self.COLUMNS)
                        + "\n")
        self._json()

    def finish(self):
        self._json(finished=True)
        self.log.info("%s: done in %s: %d prepared, %d failed%s", self.name, hms(time.time() - self.t0), self.ok,
                      self.failed, "" if self.dir is None else " (%s)" % (self.dir / "progress.tsv"))


def _one_line(e):
    text = str(e).strip()
    return text.splitlines()[0] if text else type(e).__name__


def _run_task(lung_id, fn, args, log_dir):
    """One lung (in the main process or a worker): fn(*args) with the lung's own log file
    (log_dir/lungs/<lung_id>.log). Returns ("ok", report) or ("failed", step, message): no exception crosses
    the process boundary."""
    root = logging.getLogger()
    h = None
    if log_dir is not None:
        (Path(log_dir) / "lungs").mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(Path(log_dir) / "lungs" / ("%s.log" % lung_id), mode="w")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
        root.addHandler(h)
    try:
        return ("ok", fn(*args))
    except Exception as e:                                        # one bad lung does not stop the dataset
        log.exception("%s failed", lung_id)
        return ("failed", getattr(e, "step", "prepare"), _one_line(e))
    finally:
        if h is not None:
            root.removeHandler(h)
            h.close()


def _worker_init(threads):
    """A worker process (spawned: its own CUDA context for the sign check): logging to its lungs' files only (the
    main process owns the console), the BLAS / ITK / torch threads shared out between the workers."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
        os.environ[k] = str(threads)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.INFO)
    logging.captureWarnings(True)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass


def run_lungs(name, tasks, run_dir=None, workers=1):
    """tasks: [(lung_id, fn, args)], fn(*args) -> the lung's report (fn a module-level function: workers > 1
    pickles it). workers > 1: that many lungs at a time, each in a process of its own. Returns (done, failed)."""
    progress = Progress(name, len(tasks), run_dir, workers)
    log_dir = None if run_dir is None else Path(run_dir) / "logs"
    done, failed = [], []

    def finished(lung_id, result):
        if result[0] == "ok":
            done.append(result[1])
            progress.end(lung_id, result[1])
        else:
            failed.append(dict(lung_id=lung_id, step=result[1], error="%s: %s" % (result[1], result[2])
                               if not result[2].startswith(result[1] + ":") else result[2]))
            progress.end(lung_id, error=failed[-1]["error"], step=result[1])

    if workers <= 1:
        for lung_id, fn, args in tasks:
            progress.begin(lung_id)
            finished(lung_id, _run_task(lung_id, fn, args, log_dir))
    else:
        import multiprocessing as mp
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        threads = max(1, available_cpus() // workers)
        todo, active = list(tasks), {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                 initargs=(threads,)) as pool:
            while todo or active:
                while todo and len(active) < workers:             # submitted = started: begin() is its start
                    lung_id, fn, args = todo.pop(0)
                    progress.begin(lung_id)
                    active[pool.submit(_run_task, lung_id, fn, args, log_dir)] = lung_id
                ready, _ = wait(active, return_when=FIRST_COMPLETED)
                for fut in ready:
                    lung_id = active.pop(fut)
                    try:
                        result = fut.result()
                    except Exception as e:                       # the worker died (memory, a crash)
                        log.error("%s: worker failed: %s", lung_id, e)
                        result = ("failed", "worker", _one_line(e))
                    finished(lung_id, result)
    progress.finish()
    return done, failed


def hms(s):
    if s is None:
        return "-"
    s = int(round(s))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def prepare_lung(eurelaps_config, overrides, folder, meta, steps=(), do_sign_check=True, extra=None):
    """One lung: run the missing eurelaps_lung steps, write lung.json, static.npz, prepare_report.json.
    meta: lung_id, patient_id, dataset, scanner, side (None: from the geometry), tags (the dataset's tags of this
    lung, DatasetConfig.tags); extra: more report items."""
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.problem import CollapseProblem

    from ..data.static import require_supported, tet_scale_of
    cfg = require_supported(load_config(eurelaps_config, overrides), meta["lung_id"])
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
    scale = tet_scale_of(cfg, problem)
    arrays = build_static(cfg, problem, barrier_phi(cfg), sign, meta, scale)
    write_static(paths["static"], arrays)
    info = json.loads(str(arrays["info"]))
    ntype = arrays["node_type"]
    report.update(info, nodes=int(len(arrays["pos"])), tets=int(len(arrays["tets"])),
                  surface_triangles=int(len(arrays["tris"])), clamped_triangles=int(arrays["clamped_tri"].sum()),
                  clamped_nodes=int((ntype == 2).sum()), wall_grid=list(problem.wall_grid.shape),
                  ct_density=cfg.physics.ct_density, emphysema=cfg.physics.emphysema,
                  ct_emphysema=cfg.physics.ct_emphysema, setup_dir=str(cfg.setup_dir),
                  mesh_size_mm=float(cfg.fem_setup.mesh_size_mm), stiffened_tets=int((scale > 1.0).sum()),
                  tet_scale_max=float(scale.max()),
                  hashes=dict(lung_json=file_hash(paths["config"]), problem=file_hash(cfg.setup_dir / "problem.npz")),
                  tags=list(meta.get("tags") or []),
                  versions=fem_versions(), source_config=str(eurelaps_config), overrides=list(overrides),
                  prepared=time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {}))
    paths["report"].write_text(json.dumps(report, indent=2))
    log.info("%s: %d nodes, %d tets, side %s, phi %.3f, model %s (%d tets stiffened) -> %s", meta["lung_id"],
             report["nodes"], report["tets"], info["side"], info["phi"], info["model"], report["stiffened_tets"],
             folder)
    return report


def config_lung(ds, src, f, patient, lung_id):
    """One lung of a kind-"eurelaps_configs" dataset (a run_lungs task)."""
    meta = dict(lung_id=lung_id, patient_id="%s/%s" % (ds.name, patient), dataset=ds.name, scanner=None,
                side=src.side, tags=ds.tags_of(lung_id, patient))
    trees = (json.loads(Path(f).read_text()).get("inputs") or {}).get("structures") or {}
    ov = model_overrides(ds.model, trees) + [o.replace("{patient}", patient) for o in src.overrides]
    return prepare_lung(f, ov, ds.path(ds.output_dir) / lung_id, meta, src.steps, ds.sign_check)


def run_configs(ds, only, run_dir=None, workers=1):
    """kind "eurelaps_configs": one lung per eurelaps_lung config."""
    tasks = []
    for src in ds.sources:
        files = sorted({f for pat in src.configs for f in glob.glob(str(ds.path(pat)))})
        if not files:
            log.warning("no config matches %s", src.configs)
        for f in files:
            patient = json.loads(Path(f).read_text())["patient"]
            lung_id = "%s_%s" % (ds.name, patient)
            if not only or lung_id in only or patient in only:
                tasks.append((lung_id, config_lung, (ds, src, f, patient, lung_id)))
    return run_lungs(ds.name, tasks, run_dir, workers)


def run(ds, only=None, run_dir=None, workers=1):
    """main_prepare.py: every lung of a DatasetConfig (only: lung or patient ids); run_dir: where the progress
    files and the logs go (Progress); workers: lungs at a time (run_lungs)."""
    if ds.kind == "surfaces":
        from .surfaces import run as run_surfaces
        done, failed = run_surfaces(ds, only, run_dir, workers)
    else:
        done, failed = run_configs(ds, only, run_dir, workers)
    log.info("prepared %d lungs, %d failed%s", len(done), len(failed),
             "".join("\n  %s: %s" % (x["lung_id"], x["error"]) for x in failed))
    return done, failed
