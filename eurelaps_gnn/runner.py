"""What every stage does at its start: the run folder, logging to file, the config used, the versions."""

import json
import logging
import math
import os
import sys
import time

from .versions import all_versions

log = logging.getLogger("eurelaps_gnn")
PROGRESS = "eurelaps_gnn.progress"         # the lines a brief console shows


class _Brief(logging.Filter):
    """Console in brief mode: the progress lines only (everything goes to the log file)."""

    def filter(self, record):
        return record.name == PROGRESS or record.levelno >= logging.CRITICAL


def setup_logging(log_file=None, level=logging.INFO, brief=False):
    """Console (stdout) + log_file (one at a time: a new one replaces the last). brief: the console shows the
    progress lines only (logger eurelaps_gnn.progress), the log file everything."""
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    console = next((h for h in root.handlers if getattr(h, "_eurelaps", False)), None)
    if console is None:
        console = logging.StreamHandler(sys.stdout)
        console._eurelaps = True
        root.addHandler(console)
    for f in [f for f in console.filters if isinstance(f, _Brief)]:
        console.removeFilter(f)
    logging.captureWarnings(brief)                 # Python warnings (torch's ...) to the log file, not the console
    if brief:
        console.addFilter(_Brief())
        console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    else:
        console.setFormatter(fmt)
    if log_file is not None:
        for h in [h for h in root.handlers if getattr(h, "_eurelaps_file", False)]:
            root.removeHandler(h)
            h.close()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(log_file)
        h.setFormatter(fmt)
        h._eurelaps_file = True
        root.addHandler(h)


def available_cpus():
    """The CPUs this process may use: os.cpu_count() bounded by the affinity mask and the cgroup CPU quota (a
    container: the server's JupyterHub shows 128 cores and allows 16, 2026-12-14; threads sized on 128
    oversubscribed it twenty times and a training stood still in its normaliser fit)."""
    n = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        n = min(n, len(os.sched_getaffinity(0)))
    quota = None
    try:                                                       # cgroup v2: "max 100000" or "1600000 100000"
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            quota = int(q) / int(p)
    except (OSError, ValueError):
        try:                                                   # cgroup v1
            q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if q > 0 and p > 0:
                quota = q / p
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, math.ceil(quota)))
    return max(1, n)


def memory_limit():
    """The RAM this process may use (bytes): the physical memory bounded by the cgroup limit (a container: the
    server's JupyterHub shows 2 TB and allows 128 GiB; past it the container is restarted without a trace in our logs,
    2026-12-31 and 2027-01-01). None if neither is known."""
    limits = []
    try:
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        pass
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):   # cgroup v2, v1
        try:
            v = open(f).read().strip()
        except OSError:
            continue
        if v.isdigit() and int(v) < 2 ** 60:                    # v1 "no limit" is a huge number, v2 "max"
            limits.append(int(v))
        break
    return min(limits) if limits else None


def set_threads(n):
    """CPU threads of this process: torch (if imported or importable) and the BLAS libraries started later."""
    n = max(1, int(n))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def check_new_run(run_dir, resume):
    """A training run folder that holds a run already (checkpoints, metrics.csv) is not reused unless --resume:
    a second run would append to its metrics and overwrite its checkpoints."""
    used = [p.name for p in (run_dir / "checkpoints", run_dir / "metrics.csv") if p.exists()]
    if used and not resume:
        raise SystemExit("run folder %s holds a run already (%s): --resume to continue it, or another run_name "
                         "(--set run_name=NAME)" % (run_dir, ", ".join(used)))


def start(run_dir, stage, raw, brief=False):
    """Create run_dir, log to run_dir/logs/<stage>.log, write config_used_<stage>.json (the config after
    extends and overrides) and versions.json. brief: see setup_logging."""
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "logs" / ("%s.log" % stage), brief=brief)
    (run_dir / ("config_used_%s.json" % stage)).write_text(json.dumps(raw, indent=2, default=str))
    (run_dir / "versions.json").write_text(json.dumps(dict(all_versions(), started=time.strftime(
        "%Y-%m-%d %H:%M:%S")), indent=2))
    log.info("%s: %s", stage, run_dir)
    if brief:
        logging.getLogger(PROGRESS).info("%s: details in %s", stage, run_dir / "logs" / ("%s.log" % stage))
