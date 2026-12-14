#!/usr/bin/env python
"""Run trainings one after the other from a queue file: one main_train.py command line per line.

    python scripts/run_queue.py configs/queues/night.txt

The queue file, re-read before each run (lines can be added while it runs):

    # comment
    --config configs/train/exp1_data.json --set run_name=exp1_v1
    --config configs/train/exp2_data_phys.json --set run_name=exp2_v1

A line runs once: its outcome goes to <queue>.done (jsonl: line, run, status, exit code, start, end), and a line
found there is skipped, so a restarted queue goes on where it stopped. A failed training (exit code != 0: an
error, a run_name already used) is recorded and the queue goes on. Ctrl-C stops the running training (its
checkpoint stays: add "--resume" to its line, as a new line, to continue it) and the queue. Each training's
console goes to <queue>.logs/<run>.out; its own log and metrics to <output_dir>/<run_name>/
(scripts/train_status.py). Two queues (two files) can run side by side on one GPU.
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def entries(queue):
    out = []
    for line in queue.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def done_lines(done):
    if not done.is_file():
        return set()
    return {json.loads(l)["line"] for l in done.read_text().splitlines() if l.strip()}


def run_name(args):
    for a in args:
        if a.startswith("run_name="):
            return a.split("=", 1)[1]
    try:
        cfg = args[args.index("--config") + 1]
        return Path(cfg).stem
    except (ValueError, IndexError):
        return "run"


def stamp():
    return time.strftime("%H:%M:%S")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("queue", type=Path)
    a = ap.parse_args(argv)
    queue = a.queue.resolve()
    done = queue.with_name(queue.name + ".done")
    logs = queue.with_name(queue.name + ".logs")
    logs.mkdir(exist_ok=True)
    print("%s queue %s (outcomes in %s)" % (stamp(), queue, done), flush=True)
    while True:
        seen = done_lines(done)
        todo = [l for l in entries(queue) if l not in seen]
        if not todo:
            print("%s queue empty: done" % stamp(), flush=True)
            return 0
        line = todo[0]
        args = shlex.split(line)
        name = run_name(args)
        out = logs / ("%s.out" % name)
        print("%s start %s  (%d left after it)  console: %s" % (stamp(), name, len(todo) - 1, out), flush=True)
        t0 = time.time()
        status = "ok"
        with open(out, "a") as f:
            f.write("\n=== %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), line))
            f.flush()
            p = subprocess.Popen([sys.executable, str(ROOT / "main_train.py")] + args, cwd=ROOT, stdout=f,
                                 stderr=subprocess.STDOUT)
            try:
                rc = p.wait()
            except KeyboardInterrupt:              # the child got the Ctrl-C too (same terminal)
                try:
                    rc = p.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    p.kill()
                    rc = p.wait()
                status = "interrupted"
        if status == "ok" and rc != 0:
            status = "failed"
        rec = dict(line=line, run=name, status=status, exit_code=rc, start=time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(t0)), end=time.strftime("%Y-%m-%d %H:%M:%S"),
            hours=round((time.time() - t0) / 3600, 2))
        with open(done, "a") as f:
            f.write(json.dumps(rec) + "\n")
        tail = ""
        if status == "failed":
            lines = [l for l in out.read_text().splitlines() if l.strip()]
            tail = "  | " + (lines[-1][:200] if lines else "")
        print("%s %s %s after %.2f h (exit %d)%s" % (stamp(), status, name, rec["hours"], rc, tail), flush=True)
        if status == "interrupted":
            print("%s queue stopped" % stamp(), flush=True)
            return 1


if __name__ == "__main__":
    sys.exit(main())
