#!/usr/bin/env python
"""Per-frame errors of a trained model: a CSV with a row per frame, and a summary (the worst frames, by position,
by q0, by lung).

    python scripts/eval_frames.py RUN_DIR [--checkpoint best|last|PATH] [--split val|train] [--max-frames N]
                                  [--device D] [--out CSV] [--top K]

RUN_DIR is a training run folder (<output_dir>/<run_name>): its config_used_train.json, split.json and
checkpoints/. The validation frames are the training's (every frame of the validation lungs' seeds
0..val_runs_per_lung-1); --split train: frames of the training lungs' runs (a random --max-frames of them).
The CSV goes to RUN_DIR/eval/frames_<split>_<checkpoint>.csv unless --out.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eurelaps_gnn.config import TrainConfig, load  # noqa: E402
from eurelaps_gnn.data import _loader, generation_settings  # noqa: E402
from eurelaps_gnn.data import features  # noqa: E402
from eurelaps_gnn.data.cache import Cache  # noqa: E402
from eurelaps_gnn.data.dataset import GraphDataset, _run  # noqa: E402
from eurelaps_gnn.data.samplers import FixedSampler, validation_items  # noqa: E402
from eurelaps_gnn.data.static import StaticStore, find_lungs  # noqa: E402
from eurelaps_gnn.models.base import load_model  # noqa: E402
from eurelaps_gnn.registry import METRICS  # noqa: E402
from eurelaps_gnn.runner import available_cpus, set_threads  # noqa: E402
from eurelaps_gnn.training.trainer import DTYPES, resolve_device  # noqa: E402

Q0_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, np.inf]


def train_config(run_dir, base):
    """The run's TrainConfig: config_used_train.json with the base folder of the config it came from."""
    raw = json.loads((run_dir / "config_used_train.json").read_text())
    base = base or raw.get("_base_dir")
    if base is None:
        base = ROOT / "configs" / "train"
        print("config_used_train.json has no _base_dir (a run before 2026-12-14): relative paths from %s" % base)
    cfg, _, _ = load(TrainConfig, raw, base_dir=base)
    return cfg


def frame_items(cfg, cache, split, which, max_frames, seed):
    if which == "val":
        items = validation_items(cache, split["val"], cfg.data.generate.val_runs_per_lung)
    else:
        items = [("run", e.path, k, False) for l in split["train"] for e in cache.runs(l, ("ok", "failed"))
                 for k in range(e.n_frames)]
    if max_frames and len(items) > max_frames:
        idx = np.random.default_rng(seed).choice(len(items), max_frames, replace=False)
        items = [items[i] for i in sorted(idx)]
    return items


def evaluate(model, loader, metrics, device, dtype):
    rows = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, dtype)
            U = model(batch)
            per = {}
            for name, m in metrics.items():
                for k, v in m(U, batch).items():
                    per["%s_%s" % (name, k)] = v
            for i, (info, Ug, yg, fr) in enumerate(zip(batch.graphs, batch.split(U), batch.split(batch.y),
                                                      batch.split(batch.free))):
                d = (Ug - yg).norm(dim=1)[fr]
                u = yg.norm(dim=1)[fr]
                meta = info.meta
                r = _run(meta["run"])
                k = meta["frame"]
                row = dict(lung_id=meta["lung_id"], mirrored=int(meta["mirrored"]), seed=meta["seed"], frame=k,
                           lam=float(r["lam"][k]), status=str(r["status"]), position=str(r["position"]),
                           turn=info.load.turn, q0=info.load.q0, E_Pa=float(r["E_Pa"]), s_g=info.load.s_g,
                           volume_ratio=meta["volume_ratio"], J_min_fem=meta["J_min"],
                           u_mean_fem=float(u.mean()), u_max_fem=float(u.max()),
                           err_mean=float(d.mean()), err_p95=float(torch.quantile(d.float(), 0.95)),
                           err_max=float(d.max()),
                           err_rel=float(d.mean() / u.mean().clamp_min(1e-9)))
                row.update({k2: float(v[i]) for k2, v in per.items()})
                row["run"] = meta["run"]
                rows.append(row)
    return rows


def table(title, groups, key="err_mean"):
    print("\n%s" % title)
    print("  %-34s %6s %9s %9s %9s %9s" % ("", "frames", "err mean", "err p95", "err max", "u mean"))
    for name, rs in groups:
        if not rs:
            continue
        e = np.array([r[key] for r in rs])
        print("  %-34s %6d %9.2f %9.2f %9.2f %9.2f" % (name, len(rs), e.mean(), np.percentile(e, 95), e.max(),
                                                        np.mean([r["u_mean_fem"] for r in rs])))


def summary(rows, top):
    e = np.array([r["err_mean"] for r in rows])
    print("%d frames: per-frame mean error [mm] mean %.2f, p95 %.2f, max %.2f | relative to the mean FEM "
          "displacement: mean %.2f" % (len(rows), e.mean(), np.percentile(e, 95), e.max(),
                                       np.mean([r["err_rel"] for r in rows])))
    print("\nworst %d frames (by mean error):" % top)
    print("  %-34s %5s %3s %-10s %-10s %5s %7s %5s %5s %8s %8s %8s" % (
        "lung", "seed", "fr", "position", "turn", "q0", "E_Pa", "V/V0", "Jmin", "err mean", "err max", "u max"))
    for r in sorted(rows, key=lambda r: -r["err_mean"])[:top]:
        print("  %-34s %5d %3d %-10s %-10s %5.2f %7.0f %5.2f %5.2f %8.2f %8.2f %8.2f" % (
            r["lung_id"], r["seed"], r["frame"], r["position"], r["turn"], r["q0"], r["E_Pa"], r["volume_ratio"],
            r["J_min_fem"], r["err_mean"], r["err_max"], r["u_max_fem"]))
    by = lambda f: sorted({f(r) for r in rows})
    table("by position:", [(p, [r for r in rows if r["position"] == p]) for p in by(lambda r: r["position"])])
    table("by turn:", [(t, [r for r in rows if r["turn"] == t]) for t in by(lambda r: r["turn"])])
    table("by q0:", [("%.1f-%s" % (a, "%.1f" % b if np.isfinite(b) else "inf"),
                      [r for r in rows if a <= r["q0"] < b]) for a, b in zip(Q0_BINS[:-1], Q0_BINS[1:])])
    table("by frame (lam):", [("frame %d" % k, [r for r in rows if r["frame"] == k]) for k in by(lambda r: r["frame"])])
    lungs = sorted(by(lambda r: r["lung_id"]),
                   key=lambda l: -np.mean([r["err_mean"] for r in rows if r["lung_id"] == l]))
    table("by lung (worst first):", [(l, [r for r in rows if r["lung_id"] == l]) for l in lungs])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="best", help="best | last | a path (default best)")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--max-frames", type=int, default=None, help="at most this many frames (random; default: all "
                    "for val, 5000 for train)")
    ap.add_argument("--device", default=None, help="default: the run's device (null: cuda > mps > cpu)")
    ap.add_argument("--base", default=None, help="folder of the run's config (relative paths); default: recorded")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args(argv)

    run_dir = a.run_dir.resolve()
    cfg = train_config(run_dir, a.base)
    set_threads(cfg.threads or max(1, available_cpus() // 4))
    split = json.loads((run_dir / "split.json").read_text())
    ck = Path(a.checkpoint) if a.checkpoint not in ("best", "last") else run_dir / "checkpoints" / (a.checkpoint + ".pt")
    state = torch.load(ck, map_location="cpu", weights_only=False)
    device, dtype = resolve_device(a.device or cfg.device), DTYPES[cfg.dtype]
    model = load_model(state).to(device, dtype).eval()
    print("%s: epoch %d, %s on %s" % (ck, state.get("epoch", -1), state["model"]["type"], device))

    d = cfg.data
    folders = find_lungs(d.lungs, cfg.base_dir, d.exclude)
    gen, gen_raw = generation_settings(cfg)
    cache = Cache(cfg.path(d.cache.dir), d.cache.generation, gen_raw, folders)
    cache.refresh()
    max_frames = a.max_frames if a.max_frames is not None else (None if a.split == "val" else 5000)
    items = frame_items(cfg, cache, split, a.split, max_frames, cfg.seed)
    if not items:
        raise SystemExit("no %s frame in the cache" % a.split)
    print("%d %s frames of %d lungs" % (len(items), a.split, len(split[a.split])))
    spec = features.FeatureSpec.from_dict(state["model"]["spec"])
    ds = GraphDataset(folders, spec, gen)
    loader = _loader(ds, FixedSampler(items), d.batch_graphs, d.loader_workers, spec.id)
    store = StaticStore(folders)
    metrics = {m: METRICS.build(m if isinstance(m, dict) else {"type": m}, store=store, device=device, dtype=dtype)
               for m in cfg.validate.metrics if (m if isinstance(m, str) else m.get("type")) != "nodal_error"}
    rows = evaluate(model, loader, metrics, device, dtype)

    out = a.out or run_dir / "eval" / ("frames_%s_%s.csv" % (a.split, ck.stem))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary(rows, a.top)
    print("\nper-frame table: %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
