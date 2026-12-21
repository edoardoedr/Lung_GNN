"""Per-frame errors of a surrogate against FEM frames, and their summaries (scripts/eval_frames.py,
main_evaluate.py)."""

import csv
import fnmatch
import math

import numpy as np
import torch

from ..data.dataset import _run

Q0_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, math.inf]
HILUM_BINS_MM = [0.0, 25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, math.inf]   # graph distance to the clamp


class NodeBins:
    """The nodal error [mm] of the free nodes, binned by their graph distance to the hilum (is the error a reach
    problem of the message passing? GNN_PLAN.md 6.3)."""

    def __init__(self, edges=HILUM_BINS_MM):
        self.edges = list(edges)
        self.err = [[] for _ in self.edges[:-1]]
        self.u = [[] for _ in self.edges[:-1]]

    def add(self, dist, err, u):
        idx = np.digitize(dist, self.edges[1:-1])
        for b in range(len(self.err)):
            m = idx == b
            if m.any():
                self.err[b].append(err[m].astype(np.float32))
                self.u[b].append(u[m].astype(np.float32))

    def rows(self):
        out = []
        for b, (lo, hi) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            if not self.err[b]:
                continue
            e, u = np.concatenate(self.err[b]), np.concatenate(self.u[b])
            out.append(dict(bin="%g-%s mm" % (lo, "%g" % hi if math.isfinite(hi) else "inf"), nodes=int(len(e)),
                            err_mean=float(e.mean()), err_p95=float(np.percentile(e, 95)), err_max=float(e.max()),
                            u_mean_fem=float(u.mean()), err_rel=float(e.mean() / max(u.mean(), 1e-9))))
        return out


def evaluate(model, loader, metrics, store, device, dtype, bins=None):
    """One row per frame (the loader's items are cache frames); bins: a NodeBins filled on the way."""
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
                dn = (Ug - yg).norm(dim=1)
                un = yg.norm(dim=1)
                d, u = dn[fr], un[fr]
                meta = info.meta
                r = _run(meta["run"])
                k = meta["frame"]
                s = store.get(*info.key)
                if bins is not None:
                    bins.add(s.hilum_dist.numpy()[fr.cpu().numpy()], d.cpu().numpy(), u.cpu().numpy())
                row = dict(lung_id=meta["lung_id"], patient_id=s.patient_id, dataset=s.dataset,
                           mirrored=int(meta["mirrored"]), seed=meta["seed"], frame=k,
                           lam=float(r["lam"][k]), status=str(r["status"]), position=str(r["position"]),
                           turn=info.load.turn, q0=info.load.q0, E_Pa=float(r["E_Pa"]), s_g=info.load.s_g,
                           volume_ratio=meta["volume_ratio"], J_min_fem=meta["J_min"],
                           u_mean_fem=float(u.mean()), u_max_fem=float(u.max()),
                           err_mean=float(d.mean()), err_p95=float(torch.quantile(d.float(), 0.95)),
                           err_max=float(d.max()), err_rel=float(d.mean() / u.mean().clamp_min(1e-9)))
                row.update({k2: float(v[i]) for k2, v in per.items()})
                row["run"] = meta["run"]
                rows.append(row)
    return rows


def group_of(lung_id, groups):
    """The first group whose lung-id globs match (groups: {name: [glob, ...]}), else "-"."""
    for name, pats in (groups or {}).items():
        if any(fnmatch.fnmatch(lung_id, p) for p in pats):
            return name
    return "-"


def stats(rows, key="err_mean"):
    """Aggregate of a set of frames: the per-frame mean error (mean, p95, max), relative error, and the metric
    columns' means."""
    if not rows:
        return {}
    e = np.array([r[key] for r in rows])
    out = dict(frames=len(rows), lungs=len({r["lung_id"] for r in rows}), err_mean=float(e.mean()),
               err_p95=float(np.percentile(e, 95)), err_max=float(np.max([r["err_max"] for r in rows])),
               err_rel=float(np.mean([r["err_rel"] for r in rows])),
               u_mean_fem=float(np.mean([r["u_mean_fem"] for r in rows])))
    for c in ("collapse_percent_error_abs", "collapse_percent_error_signed", "surface_distance_assd", "admissibility_tets_inverted",
              "admissibility_tets_below_phi", "admissibility_J_min", "physics_residual_mean_mm"):
        vals = [r[c] for r in rows if c in r and np.isfinite(r[c])]
        if vals:
            out[c + "_mean"] = float(np.mean(vals))
    if "admissibility_tets_inverted" in rows[0]:
        out["frames_with_inverted_tets"] = int(sum(r["admissibility_tets_inverted"] > 0 for r in rows))
    if "physics_residual_mean_mm" in rows[0]:                # its mean leaves these out (no residual)
        out["frames_without_residual"] = int(sum(not np.isfinite(r["physics_residual_mean_mm"]) for r in rows))
    return out


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def table(title, groups, key="err_mean"):
    print("\n%s" % title)
    print("  %-34s %6s %9s %9s %9s %9s %8s" % ("", "frames", "err mean", "err p95", "err max", "u mean", "coll.%"))
    for name, rs in groups:
        if not rs:
            continue
        e = np.array([r[key] for r in rs])
        cp = [r["collapse_percent_error_abs"] for r in rs if "collapse_percent_error_abs" in r]
        print("  %-34s %6d %9.2f %9.2f %9.2f %9.2f %8s" % (
            name, len(rs), e.mean(), np.percentile(e, 95), e.max(), np.mean([r["u_mean_fem"] for r in rs]),
            "%.2f" % np.mean(cp) if cp else "-"))


def bins_table(rows):
    print("\nby distance to the hilum (nodes; error per node):")
    print("  %-14s %9s %9s %9s %9s %9s %8s" % ("", "nodes", "err mean", "err p95", "err max", "u mean", "rel"))
    for b in rows:
        print("  %-14s %9d %9.2f %9.2f %9.2f %9.2f %8.3f" % (b["bin"], b["nodes"], b["err_mean"], b["err_p95"],
                                                             b["err_max"], b["u_mean_fem"], b["err_rel"]))


def summary(rows, top, groups=None, bins=None):
    """Print the worst frames and the tables (by group, position, turn, q0, frame, lung, hilum distance)."""
    e = np.array([r["err_mean"] for r in rows])
    print("%d frames: per-frame mean error [mm] mean %.2f, p95 %.2f, max %.2f | relative to the mean FEM "
          "displacement: mean %.2f" % (len(rows), e.mean(), np.percentile(e, 95), e.max(),
                                       np.mean([r["err_rel"] for r in rows])))
    print("\nworst %d frames (by mean error):" % top)
    print("  %-34s %5s %3s %-12s %5s %7s %5s %5s %8s %8s %8s" % (
        "lung", "seed", "fr", "position", "q0", "E_Pa", "V/V0", "Jmin", "err mean", "err max", "u max"))
    for r in sorted(rows, key=lambda r: -r["err_mean"])[:top]:
        print("  %-34s %5d %3d %-12s %5.2f %7.0f %5.2f %5.2f %8.2f %8.2f %8.2f" % (
            r["lung_id"], r["seed"], r["frame"], r["position"], r["q0"], r["E_Pa"], r["volume_ratio"],
            r["J_min_fem"], r["err_mean"], r["err_max"], r["u_max_fem"]))
    by = lambda f: sorted({f(r) for r in rows})
    if groups:
        table("by group:", [(g, [r for r in rows if group_of(r["lung_id"], groups) == g])
                            for g in list(groups) + ["-"]])
    table("by position:", [(p, [r for r in rows if r["position"] == p]) for p in by(lambda r: r["position"])])
    table("by turn:", [(t, [r for r in rows if r["turn"] == t]) for t in by(lambda r: r["turn"])])
    table("by q0:", [("%.1f-%s" % (a, "%.1f" % b if np.isfinite(b) else "inf"),
                      [r for r in rows if a <= r["q0"] < b]) for a, b in zip(Q0_BINS[:-1], Q0_BINS[1:])])
    table("by frame (lam):", [("frame %d" % k, [r for r in rows if r["frame"] == k]) for k in by(lambda r: r["frame"])])
    lungs = sorted(by(lambda r: r["lung_id"]),
                   key=lambda l: -np.mean([r["err_mean"] for r in rows if r["lung_id"] == l]))
    table("by lung (worst first):", [(l, [r for r in rows if r["lung_id"] == l]) for l in lungs])
    if bins:
        bins_table(bins)
