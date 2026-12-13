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


def prepare_lung(eurelaps_config, overrides, folder, meta, steps=(), do_sign_check=True, extra=None):
    """One lung: run the missing eurelaps_lung steps, write lung.json, static.npz, prepare_report.json.
    meta: lung_id, patient_id, dataset, scanner, side (None: from the geometry); extra: more report items."""
    from eurelaps_lung.config import load_config
    from eurelaps_lung.fem.problem import CollapseProblem
    from eurelaps_lung.runner import run_steps

    from ..data.static import require_fast
    cfg = require_fast(load_config(eurelaps_config, overrides), meta["lung_id"])
    if not (cfg.setup_dir / "problem.npz").is_file():
        if not steps:
            raise FileNotFoundError("%s: no problem.npz and no steps to build it" % cfg.setup_dir)
        log.info("%s: running eurelaps_lung steps %s", meta["lung_id"], list(steps))
        try:
            run_steps(cfg, list(steps))
        except SystemExit as e:          # run_steps exits on a failed step (its CLI): here one lung fails, not the dataset
            raise RuntimeError("%s: eurelaps_lung steps %s failed (exit %s; the step's error is logged above)"
                               % (meta["lung_id"], list(steps), e.code)) from None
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


def run(ds, only=None):
    """main_prepare.py: every lung of a DatasetConfig (only: lung or patient ids)."""
    if ds.kind == "surfaces":
        from .surfaces import run as run_surfaces
        done, failed = run_surfaces(ds, only, prepare_lung)
    else:
        done, failed = run_configs(ds, only)
    log.info("prepared %d lungs, %d failed%s", len(done), len(failed),
             "".join("\n  %s: %s" % (x["lung_id"], x["error"]) for x in failed))
    return done, failed


def run_configs(ds, only):
    """kind "eurelaps_configs": one lung per eurelaps_lung config."""
    out = ds.path(ds.output_dir)
    done, failed = [], []
    for src in ds.sources:
        files = sorted({f for pat in src.configs for f in glob.glob(str(ds.path(pat)))})
        if not files:
            log.warning("no config matches %s", src.configs)
        for f in files:
            patient = json.loads(Path(f).read_text())["patient"]
            lung_id = "%s_%s" % (ds.name, patient)
            if only and lung_id not in only and patient not in only:
                continue
            meta = dict(lung_id=lung_id, patient_id="%s/%s" % (ds.name, patient), dataset=ds.name,
                        scanner=None, side=src.side)
            ov = [o.replace("{patient}", patient) for o in src.overrides]
            try:
                done.append(prepare_lung(f, ov, out / lung_id, meta, src.steps, ds.sign_check))
            except Exception as e:                                # one bad lung does not stop the dataset
                log.exception("%s failed", lung_id)
                failed.append(dict(lung_id=lung_id, error=str(e)))
    return done, failed
