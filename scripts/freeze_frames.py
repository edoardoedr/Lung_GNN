#!/usr/bin/env python
"""The frame set (frames.json, eurelaps_gnn/data/manifest.py) of a training that did not freeze its own: another
architecture then trains on the same runs and validates on the same frames (data.cache.frames_from).

    python scripts/freeze_frames.py RUN_DIR --out FILE.json

From RUN_DIR's config, split.json and data_seen.jsonl (the runs per lung at each epoch): the training runs are each
lung's first k in completion order, k = its runs at the last epoch; the validation runs those of the seeds
0..val_runs_per_lung-1 among the runs of the first epoch (the validation set is fixed at the start), and of their
frames the ones it validated on (validate.max_samples, drawn with its seed as the training did). It says whether
the cache grew during the training (then its early epochs saw fewer runs than the frame set) and prints the
validation frames' signature, to compare with the one of its evaluations. Nothing else is written.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eurelaps_gnn.data import manifest  # noqa: E402
from eurelaps_gnn.data.cache import Cache  # noqa: E402
from eurelaps_gnn.evaluation.split import train_config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default=None, help="folder of the run's config (relative paths); default: recorded")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit("%s exists: a frame set in use is not overwritten" % a.out)
    if (a.run_dir / manifest.FILE).is_file() and manifest.read(a.run_dir / manifest.FILE)["train"] is not None:
        raise SystemExit("%s froze its own frame set: use %s" % (a.run_dir, a.run_dir / manifest.FILE))
    cfg = train_config(a.run_dir, a.base)
    d = cfg.data
    if d.source != "cache":
        raise SystemExit("%s: data.source %s (only a training from the cache has a recoverable frame set)" % (a.run_dir, d.source))
    split = json.loads((a.run_dir / "split.json").read_text())
    seen = [json.loads(x) for x in (a.run_dir / "data_seen.jsonl").read_text().splitlines() if x.strip()]
    first, last = seen[0]["runs"], seen[-1]["runs"]
    cache = Cache(cfg.path(d.cache.dir), d.cache.generation, check_versions=False)

    def seen_runs(lung, counts):
        runs, k = cache.finished(lung), counts.get(lung, 0)
        if len(runs) < k:
            raise SystemExit("%s: %d runs in the cache, the training saw %d: its frame set is not recoverable" % (
                lung, len(runs), k))
        return runs[:k]

    keep, until = tuple(d.sampler.keep), d.cache.until
    train = {}
    for l in split["train"]:
        runs = [e for e in seen_runs(l, last) if e.status in keep and e.n_frames > 0
                and (until is None or e.time <= until)]
        train[l] = runs[:d.cache.max_runs_per_lung] if d.cache.max_runs_per_lung is not None else runs
    val = {l: [e for e in seen_runs(l, first) if e.n_frames > 0 and e.seed < d.generate.val_runs_per_lung]
           for l in split["val"]}
    items = manifest.subset(manifest.items_of(val), cfg.validate.max_samples, cfg.seed)
    m = manifest.make(d.cache.generation, train, val, dict(from_run=str(a.run_dir), epochs=len(seen),
                                                         max_samples=cfg.validate.max_samples, seed=cfg.seed), items)
    grew = sum(last.get(l, 0) - first.get(l, 0) for l in split["train"])
    after = sum(len(cache.finished(l)) - last.get(l, 0) for l in split["train"])
    print("training runs: %d of %d lungs [%s]; %+d during the training%s; %d more in the cache since" % (
        sum(map(len, train.values())), len(train), m["signature"]["train"], grew,
        " (its early epochs drew from fewer runs)" if grew else "", after))
    print("validation: %d frames of %d lungs [%s, %s, %s]" % (len(items), len(val), d.cache.generation,
                                                             m["signature"]["val"], m["fingerprint"]["val"]))
    print("written: %s" % manifest.write(m, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
