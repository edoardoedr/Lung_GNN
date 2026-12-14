"""What every stage does at its start: the run folder, logging to file, the config used, the versions."""

import json
import logging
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
