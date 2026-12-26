"""main_evaluate.py: several trained runs against the FEM frames of test lungs (GNN_PLAN.md 12.1); against the
real collapsed lungs: real.py; on the frames of each run's own split (its validation patients): split.py.

Per run, in <run>/eval/<name>/: frames.csv (a row per frame: errors, load, metrics, group), summary.json (overall,
per group, per lung, by position, by q0, by distance to the hilum); with output_dir, <output_dir>/<name>/
comparison.csv and .json (one row per run and group). A test lung of a run's training patient is refused
(allow_training_patients: false), so the numbers are those of geometries the network has never seen.
"""

import glob
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from ..config import GenerateConfig, build, read_json, strip_comments
from ..data import _loader
from ..data.cache import Cache
from ..data.dataset import GraphDataset
from ..data.features import FeatureSpec
from ..data.samplers import FixedSampler
from ..data.static import StaticStore, find_lungs
from ..models.base import load_model
from ..registry import METRICS
from . import frames as F

log = logging.getLogger(__name__)


def resolve_device(name):
    from ..inference.surrogate import pick_device
    return pick_device(name)


def run_folders(cfg):
    out = []
    for pat in cfg.runs:
        p = cfg.path(pat)
        hits = sorted(glob.glob(str(p)))
        if not hits:
            raise FileNotFoundError("runs: nothing matches %s" % p)
        out += [Path(h) for h in hits if (Path(h) / "checkpoints").is_dir()]
    if not out:
        raise FileNotFoundError("runs: no training run folder (with checkpoints/) in %s" % cfg.runs)
    return out


def frame_items(cfg, cache, lungs):
    items = []
    for l in lungs:
        for e in cache.runs(l, ("ok", "failed"), cfg.cache.until, cfg.cache.max_runs_per_lung):
            items += [("run", e.path, k, False) for k in range(e.n_frames)]
    if cfg.max_frames and len(items) > cfg.max_frames:
        idx = np.random.default_rng(cfg.seed).choice(len(items), cfg.max_frames, replace=False)
        items = [items[i] for i in sorted(idx)]
    return items


def check_unseen(run_dir, store, lungs, allow):
    """The test lungs' patients must not be training patients of the run (split.json)."""
    f = run_dir / "split.json"
    if not f.is_file():
        log.warning("%s: no split.json, the test lungs are not checked against its training patients", run_dir)
        return []
    split = json.loads(f.read_text())
    train_p = {p for p, s in split.get("patients", {}).items() if s == "train"}
    seen = sorted({l for l in lungs if store[l].patient_id in train_p} | (set(lungs) & set(split.get("train", []))))
    if seen and not allow:
        raise ValueError("%s was trained on test lungs %s (allow_training_patients: true to evaluate anyway)"
                         % (run_dir.name, ", ".join(seen)))
    return seen


def evaluate_run(cfg, run_dir, cache, folders, items, gen, device, check=True, extra=None):
    """One run: frames.csv, summary.json in <run>/eval/<name>/; returns (rows, summary, bins). check: the lungs
    must not be the run's training patients; extra: more summary keys."""
    ck = run_dir / "checkpoints" / ("%s.pt" % cfg.checkpoint)
    state = torch.load(ck, map_location="cpu", weights_only=False)
    model = load_model(state).to(device, torch.float32).eval()
    spec = FeatureSpec.from_dict(state["model"]["spec"])
    store = StaticStore(folders)
    lung_ids = sorted({Path(it[1]).parent.name for it in items})
    seen = check_unseen(run_dir, store, lung_ids, cfg.allow_training_patients) if check else []
    ds = GraphDataset(folders, spec, gen)
    loader = _loader(ds, FixedSampler(items), cfg.batch_graphs, cfg.loader_workers, spec.id)
    metrics = {}
    for m in cfg.metrics:
        name = m if isinstance(m, str) else m.get("type")
        if name != "nodal_error":                                # the frame rows have it
            metrics[name] = METRICS.build(m if isinstance(m, dict) else {"type": m}, store=store, device=device,
                                          dtype=torch.float32)
    t0 = time.time()
    bins = F.NodeBins()
    rows = F.evaluate(model, loader, metrics, store, device, torch.float32, bins)
    for r in rows:
        r["group"] = F.group_of(r["lung_id"], cfg.groups)
        if r["group"] == "-" and not cfg.groups:
            r["group"] = r["dataset"]                            # no groups: one per dataset
    out = run_dir / "eval" / cfg.name
    F.write_csv(rows, out / "frames.csv")
    by = lambda key: {v: F.stats([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
    summary = dict(run=str(run_dir), checkpoint=str(ck), epoch=state.get("epoch"), model=state["model"]["type"],
                   generation=str(cache.dir), lungs=len(lung_ids), frames=len(rows), training_lungs_evaluated=seen,
                   seconds=round(time.time() - t0, 1), overall=F.stats(rows), groups=by("group"),
                   positions=by("position"), lungs_detail=by("lung_id"), hilum_distance=bins.rows(),
                   q0={"%.1f-%s" % (a, b): F.stats([r for r in rows if a <= r["q0"] < b])
                       for a, b in zip(F.Q0_BINS[:-1], F.Q0_BINS[1:]) if any(a <= r["q0"] < b for r in rows)},
                   **(extra or {}))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return rows, summary, bins


def run(cfg, top=15):
    """main_evaluate.py; returns {run name: summary}. against "real": evaluation/real.py."""
    if cfg.against == "real":
        from .real import run_real
        return run_real(cfg, top)
    if cfg.against == "split":
        return run_split(cfg, top)
    device = resolve_device(cfg.device)
    folders = find_lungs(cfg.lungs, cfg.base_dir, cfg.exclude)
    if not folders:
        raise ValueError("lungs: no prepared lung (a folder with static.npz) matches %s" % cfg.lungs)
    gen_raw = strip_comments(read_json(cfg.path(cfg.generate)))
    gen = build(GenerateConfig, gen_raw, "generate")
    root = cfg.path(cfg.cache.dir)
    if not (root / cfg.cache.generation / "generation.json").is_file():
        raise FileNotFoundError("no cache generation %s: generate the test lungs' runs first (main_generate.py "
                                "--lungs ... --generation %s)" % (root / cfg.cache.generation, cfg.cache.generation))
    cache = Cache(root, cfg.cache.generation, gen_raw, folders)
    cache.refresh()
    missing = [l for l in folders if not cache.runs(l, ("ok", "failed"))]
    if missing:
        log.warning("%d test lung(s) without runs in %s: %s", len(missing), cache.dir, ", ".join(missing))
    items = frame_items(cfg, cache, list(folders))
    if not items:
        raise ValueError("no frame of the test lungs in %s" % cache.dir)
    log.info("%d frames of %d lungs (%s), device %s", len(items), len(folders) - len(missing), cache.dir, device)
    results = {}
    for run_dir in run_folders(cfg):
        log.info("=== %s ===", run_dir.name)
        rows, s, bins = evaluate_run(cfg, run_dir, cache, folders, items, gen, device)
        print("\n=================== %s (epoch %s, %s) ===================" % (run_dir.name, s["epoch"], s["model"]))
        F.summary(rows, top, cfg.groups, bins.rows())
        print("\nwritten: %s" % (run_dir / "eval" / cfg.name))
        results[run_dir.name] = s
    comparison(cfg, results)
    return results


def run_split(cfg, top=15):
    """against "split": each run on the frames of its own split cfg.split (val | train), its own lungs and
    generation; the comparison says which runs share the same frames (signature)."""
    from ..data.manifest import fingerprint, generation_of, signature
    from .split import split_frames, train_config
    device = resolve_device(cfg.device)
    results = {}
    for run_dir in run_folders(cfg):
        if not (run_dir / "split.json").is_file():
            log.warning("%s: no split.json, skipped", run_dir)
            continue
        log.info("=== %s ===", run_dir.name)
        tcfg = train_config(run_dir)
        folders, cache, gen, items, ids = split_frames(tcfg, run_dir, cfg.split, cfg.max_frames, cfg.seed,
                                                         cfg.path(cfg.frames))
        if not items:
            log.warning("%s: no %s frame in %s, skipped", run_dir.name, cfg.split, cache.dir)
            continue
        sig, fp = signature(items), fingerprint(items, cache)
        rows, s, bins = evaluate_run(cfg, run_dir, cache, folders, items, gen, device, check=cfg.split == "val",
                                     extra=dict(split=cfg.split, split_lungs=len(ids), frames_signature=sig,
                                                frames_fingerprint=fp, frames_generation=generation_of(items)))
        print("\n=================== %s (epoch %s, %s): %s, %d lungs, %d frames [%s, %s, %s] ===================" % (
            run_dir.name, s["epoch"], s["model"], cfg.split, len(ids), len(items), s["frames_generation"], sig, fp))
        F.summary(rows, top, cfg.groups or None, bins.rows())
        print("\nwritten: %s" % (run_dir / "eval" / cfg.name))
        results[run_dir.name] = s
    if not results:
        raise ValueError("no run evaluated (runs: %s)" % cfg.runs)
    sets = {s["frames_fingerprint"] for s in results.values()}       # generation and run times included
    if len(sets) > 1:
        same = len({s["frames_signature"] for s in results.values()}) == 1
        log.warning("the runs were evaluated on %d different frame sets (fingerprints; %s): compare within the same "
                    "fingerprint (frames: one frames.json for every run)", len(sets),
                    "same signature: runs solved again or another generation" if same else "other splits or frames")
    comparison(cfg, results)
    return results


COLUMNS = (("err_mean", "err mean"), ("err_p95", "err p95"), ("err_max", "err max"), ("err_rel", "rel"),
           ("surface_distance_assd_mean", "ASSD"), ("collapse_percent_error_abs_mean", "coll.% abs"),
           ("admissibility_tets_inverted_mean", "inverted"),
           ("admissibility_tets_below_phi_mean", "<phi"), ("frames_with_inverted_tets", "fr.inv"))


def comparison(cfg, results):
    """One line per run and group (all, then each group): the table to compare the networks."""
    rows = []
    for name, s in results.items():
        for g, st in [("all", s["overall"])] + sorted(s["groups"].items()):
            rows.append(dict(run=name, group=g, frames=st.get("frames"), lungs=st.get("lungs"),
                             frames_signature=s.get("frames_signature"), **{k: st.get(k) for k, _ in COLUMNS},
                             frames_generation=s.get("frames_generation"),
                             frames_fingerprint=s.get("frames_fingerprint")))
    print("\n=================== comparison (%s) ===================" % cfg.name)
    sig = any(r["frames_signature"] for r in rows)
    print("  %-22s %-10s %6s " % ("run", "group", "frames") + ("%-11s" % "frame set" if sig else "")
          + " ".join("%10s" % h for _, h in COLUMNS))
    for r in rows:
        print("  %-22s %-10s %6s " % (r["run"], r["group"][:10], r["frames"])
              + ("%-11s" % r["frames_signature"] if sig else "") + " ".join(
            "%10s" % ("-" if r[k] is None else ("%d" % r[k] if isinstance(r[k], int) else "%.2f" % r[k]))
            for k, _ in COLUMNS))
    if cfg.output_dir:
        out = cfg.path(cfg.output_dir) / cfg.name
        F.write_csv(rows, out / "comparison.csv")
        (out / "comparison.json").write_text(json.dumps(results, indent=2, default=str))
        print("\nwritten: %s" % out)
    return rows
