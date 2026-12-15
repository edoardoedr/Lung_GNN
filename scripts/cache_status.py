#!/usr/bin/env python
"""Where a generation is, from another terminal (or after it): runs ok / failed, the throughput (overall, in the
last minutes, per worker), the solve time, the failures by q0 and position, the collapse reached (volume ratio
of the last frame) and the errors. Reads only the index lines (<cache>/<generation>/index/*.jsonl).

    python scripts/cache_status.py /home/jovyan/Dataset_Lungs/GNN/cache/probe [--watch 60] [--recent 10]
        [--lungs 'luna16_*'] [--target 50]

--watch S: refresh every S s (Ctrl-C to stop); --recent M: the throughput of the last M minutes; --lungs GLOB:
only the runs of these lung ids (fnmatch: a new dataset in an old generation, its own throughput); --target N:
the runs still missing to N per lung (lungs of lungs.json matching --lungs) and the ETA at the recent throughput.
"""

import argparse
import fnmatch
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np


def read_index(gen_dir):
    """The index lines (a line being written is skipped), with the worker's name."""
    out = []
    for f in sorted((gen_dir / "index").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                out.append(dict(json.loads(line), worker=f.stem))
            except json.JSONDecodeError:
                pass
    return out


def pct(a, qs=(5, 50, 95), fmt="%.2f"):
    return "-" if not len(a) else "/".join(fmt % v for v in np.percentile(a, qs))


def hms(s):
    s = int(round(s))
    return "%d:%02d:%02d" % (s // 3600, s % 3600 // 60, s % 60)


def report(gen_dir, recent_min, pattern=None, target=None):
    rows = read_index(gen_dir)
    lungs = json.loads((gen_dir / "lungs.json").read_text()) if (gen_dir / "lungs.json").is_file() else {}
    if pattern:
        rows = [r for r in rows if fnmatch.fnmatch(r["lung_id"], pattern)]
        lungs = {k: v for k, v in lungs.items() if fnmatch.fnmatch(k, pattern)}
    frames = json.loads((gen_dir / "generation.json").read_text()).get("generate", {}).get("frames") \
        if (gen_dir / "generation.json").is_file() else None
    now = time.time()
    print("%s%s  (%s)\n" % (gen_dir, "  lungs %s" % pattern if pattern else "", time.strftime("%H:%M:%S")))
    if not rows:
        print("no finished run yet")
        return
    t = np.array([r["time"] for r in rows])
    ok = [r for r in rows if r["status"] == "ok"]
    err = [r for r in rows if "error" in (r.get("params") or {})]
    failed = [r for r in rows if r["status"] != "ok" and r not in err]
    span_h = max(t.max() - t.min(), 1.0) / 3600.0
    window_min = min(recent_min, max((now - t.min()) / 60.0, 1e-3))    # not more than the generation has run
    recent = t > now - 60 * window_min
    print("runs %d: ok %d, failed %d (solver), error %d | lungs with runs %d / %d | frames %d" % (
        len(rows), len(ok), len(failed), len(err), len({r["lung_id"] for r in rows}), len(lungs),
        sum(r["n_frames"] for r in rows)))
    print("throughput: %.0f runs/h overall (%s from the first run), %.0f runs/h in the last %.0f min | last run %s ago"
          % (len(rows) / span_h, hms(t.max() - t.min()), recent.sum() * 60.0 / window_min, window_min,
             hms(now - t.max())))
    if target:
        have = Counter(r["lung_id"] for r in rows)
        ids = set(lungs) | set(have)
        missing = sum(max(0, target - have[k]) for k in ids)
        per = np.array([have[k] for k in ids])
        rate = recent.sum() * 60.0 / window_min
        print("target %d per lung: %d lungs, runs per lung min/median/max %d/%d/%d, %d runs missing, ETA %s at %.0f "
              "runs/h" % (target, len(ids), per.min(), np.median(per), per.max(), missing,
                          hms(missing / rate * 3600) if rate > 0 else "-", rate))
    w = Counter(r["worker"] for r in rows)
    wr = Counter(r["worker"] for r, x in zip(rows, recent) if x)
    print("per worker: " + ", ".join("%s %d (%.0f/h now)" % (k, w[k], wr[k] * 60.0 / window_min) for k in sorted(w)))
    el = np.array([r["params"].get("elapsed_s", np.nan) for r in ok], float)
    el = el[np.isfinite(el)]
    print("solve time of an ok run [s] p5/50/95: %s, max %.0f" % (pct(el, fmt="%.0f"), el.max() if len(el) else 0))

    def last(r, k):
        v = (r["params"].get("frames") or {}).get(k) or []
        return v[-1] if v else np.nan
    vr = np.array([last(r, "volume_ratio") for r in ok], float)
    jm = np.array([last(r, "J_min") for r in ok], float)
    print("collapse reached (ok runs, last frame): volume ratio p5/50/95 %s | J_min p5/50/95 %s" % (
        pct(vr[np.isfinite(vr)]), pct(jm[np.isfinite(jm)])))

    print("\nfailures by q0 (solver failures / runs; frames reached of %s):" % (frames or "?"))
    drawn = [r for r in rows if r not in err]
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = [r for r in drawn if lo <= r["params"].get("q0", -1) < hi]
        if b:
            bf = [r for r in b if r["status"] != "ok"]
            print("  q0 %4.1f-%-4s %4d runs, failed %3d (%4.1f %%)%s" % (
                lo, "" if hi == np.inf else "%.1f" % hi, len(b), len(bf), 100.0 * len(bf) / len(b),
                "  frames reached %s" % pct([r["n_frames"] for r in bf], (50,), "%.0f") if bf else ""))
    pos = Counter(r["params"].get("position") for r in drawn)
    posf = Counter(r["params"].get("position") for r in drawn if r["status"] != "ok")
    print("by position: " + ", ".join("%s %d (failed %d)" % (k, pos[k], posf[k]) for k in sorted(pos, key=str)))
    if err:
        print("\nerrors (%d):" % len(err))
        for msg, n in Counter(r["params"]["error"].splitlines()[0][:120] for r in err).most_common(5):
            print("  %4d  %s" % (n, msg))
    per_lung = Counter(r["lung_id"] for r in rows if r["status"] != "ok")
    if per_lung:
        print("\nlungs with the most failures: " + ", ".join("%s %d" % kv for kv in per_lung.most_common(5)))
    print("\nworker logs: %s/_generate/logs/" % gen_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("generation", help="the generation folder: <cache>/<generation>")
    ap.add_argument("--watch", type=float, default=0, metavar="S")
    ap.add_argument("--recent", type=float, default=10, metavar="M")
    ap.add_argument("--lungs", default=None, metavar="GLOB", help="only these lung ids (fnmatch)")
    ap.add_argument("--target", type=int, default=None, metavar="N", help="runs per lung wanted: missing, ETA")
    a = ap.parse_args()
    gen_dir = Path(a.generation)
    if not (gen_dir / "index").is_dir():
        print("no index in %s (a generation folder: <cache>/<generation>)" % gen_dir)
        return 1
    while True:
        if a.watch:
            print("\033[2J\033[H", end="")
        report(gen_dir, a.recent, a.lungs, a.target)
        if not a.watch:
            return 0
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
