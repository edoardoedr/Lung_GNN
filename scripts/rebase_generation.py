#!/usr/bin/env python
"""Move a cache generation to new sampling settings, keeping the runs the new settings would draw identically
and dropping the others (they are solved again, with the new draw, by the next generator run).

    python scripts/rebase_generation.py CACHE/GENERATION --config configs/generate.json            # report
    python scripts/rebase_generation.py CACHE/GENERATION --config configs/generate.json --apply    # do it

Only the `sampling` section may differ (frames, max_solve_s, seed, lung_overrides change a run without its
drawn values showing it). A run is kept when the new law draws the same values for its (lung, seed): the same
eurelaps_lung overrides (E, q0, gravity directions and turn, nu), compared as the exact strings the worker
used. A run's draw is a function of its own Sobol point, one coordinate per parameter, so a change of one
parameter's law drops only the runs whose value changes (2026-12-14: turn {"inflated": 0.8, "collapsing":
0.2} -> {"inflated": 1.0} drops the collapsing runs, the rest is what the new law gives).

The generator must be stopped (no claim in the generation). --apply moves the dropped run files to
GENERATION/_dropped/<time>/ (delete it when satisfied), rewrites the index files without their lines and
writes generation.json with the new settings (the old ones under "rebased").
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eurelaps_gnn.config import GenerateConfig, build, read_json, strip_comments  # noqa: E402
from eurelaps_gnn.generate import sampling  # noqa: E402


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".%d.tmp" % os.getpid())
    tmp.write_text(text)
    os.replace(tmp, path)


def plan(gdir, new_raw):
    """([(index file, kept lines, dropped lines)], reasons Counter, kept by lung, dropped by lung)."""
    stored = json.loads((gdir / "generation.json").read_text())
    old = strip_comments(stored["generate"])
    if {k: v for k, v in old.items() if k != "sampling"} != {k: v for k, v in new_raw.items() if k != "sampling"}:
        diff = sorted(k for k in set(old) | set(new_raw) if k != "sampling" and old.get(k) != new_raw.get(k))
        raise SystemExit("only 'sampling' may change; these differ too: %s (a new generation is needed)" % diff)
    gen = build(GenerateConfig, new_raw, "generate")
    lungs = json.loads((gdir / "lungs.json").read_text())
    sides = {}

    def side(lung_id):
        if lung_id not in sides:
            sides[lung_id] = json.loads((Path(lungs[lung_id]["folder"]) / "prepare_report.json").read_text())["side"]
        return sides[lung_id]

    out, reasons, kept, dropped = [], Counter(), Counter(), Counter()
    for f in sorted((gdir / "index").glob("*.jsonl")):
        keep, drop = [], []
        for line in f.read_text().splitlines(keepends=True):
            if not line.strip():
                continue
            if not line.endswith("\n"):
                raise SystemExit("%s ends with an incomplete line: is a generator still running?" % f)
            r = json.loads(line)
            d = sampling.draw(gen.sampling, gen.seed, r["lung_id"], side(r["lung_id"]), r["seed"])
            if sampling.overrides(d) == r["params"].get("overrides"):
                keep.append(line)
                kept[r["lung_id"]] += 1
            else:
                drop.append(line)
                dropped[r["lung_id"]] += 1
                p = r["params"]
                why = [k for k in ("E_Pa", "q0", "e_col", "position", "turn", "nu")
                       if json.dumps(p.get(k)) != json.dumps(getattr(d, k) if not isinstance(getattr(d, k), tuple)
                                                             else list(getattr(d, k)))]
                reasons[", ".join("%s %s -> %s" % (k, p.get(k), getattr(d, k)) if k in ("turn", "position") else k
                                  for k in why) or "overrides"] += 1
        out.append((f, keep, drop))
    return stored, out, reasons, kept, dropped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("generation_dir", type=Path)
    ap.add_argument("--config", required=True, help="the new GenerateConfig (e.g. configs/generate.json)")
    ap.add_argument("--apply", action="store_true", help="do it (default: report only)")
    a = ap.parse_args(argv)
    gdir = a.generation_dir.resolve()
    if not (gdir / "generation.json").is_file():
        raise SystemExit("%s: no generation.json" % gdir)
    claims = [p for p in (gdir / "claims").rglob("*") if p.is_file()] if (gdir / "claims").is_dir() else []
    if claims:
        raise SystemExit("%d claims in %s: stop the generator first (Ctrl-C, it stops after the current runs)"
                         % (len(claims), gdir / "claims"))
    new_raw = strip_comments(read_json(Path(a.config)))
    stored, out, reasons, kept, dropped = plan(gdir, new_raw)
    n_keep, n_drop = sum(kept.values()), sum(dropped.values())
    print("%s: %d runs kept, %d dropped (%d lungs)" % (gdir, n_keep, n_drop, len(set(kept) | set(dropped))))
    for why, n in reasons.most_common():
        print("  dropped: %-50s %d" % (why, n))
    if dropped:
        per = sorted(kept[l] for l in set(kept) | set(dropped))
        print("  runs kept per lung: min %d, median %d, max %d" % (per[0], per[len(per) // 2], per[-1]))
    if not a.apply:
        print("report only: --apply to do it")
        return 0
    if not n_drop and strip_comments(stored["generate"]) == new_raw:
        print("nothing to do")
        return 0
    trash = gdir / "_dropped" / time.strftime("%Y%m%d_%H%M%S")
    for f, keep, drop in out:
        for line in drop:
            r = json.loads(line)
            src = gdir / r["path"]
            if src.is_file():
                dst = trash / r["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
        if drop:
            trash.mkdir(parents=True, exist_ok=True)
            (trash / "index").mkdir(exist_ok=True)
            (trash / "index" / f.name).write_text("".join(drop))
            write_atomic(f, "".join(keep))
    hist = stored.get("rebased", []) + [dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), previous=stored["generate"],
                                             kept=n_keep, dropped=n_drop, dropped_to=str(trash))]
    write_atomic(gdir / "generation.json", json.dumps(dict(stored, generate=new_raw, rebased=hist), indent=2))
    print("done: dropped runs in %s (delete it when satisfied); generation.json has the new settings" % trash)
    return 0


if __name__ == "__main__":
    sys.exit(main())
