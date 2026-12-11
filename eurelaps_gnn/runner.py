"""What every stage does at its start: the run folder, logging to file, the config used, the versions."""

import json
import logging
import sys
import time

from .versions import all_versions

log = logging.getLogger("eurelaps_gnn")


def setup_logging(log_file=None, level=logging.INFO):
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and getattr(h, "_eurelaps", False) for h in root.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        h._eurelaps = True
        root.addHandler(h)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(log_file)
        h.setFormatter(fmt)
        root.addHandler(h)


def start(run_dir, stage, raw):
    """Create run_dir, log to run_dir/logs/<stage>.log, write config_used_<stage>.json (the config after
    extends and overrides) and versions.json."""
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "logs" / ("%s.log" % stage))
    (run_dir / ("config_used_%s.json" % stage)).write_text(json.dumps(raw, indent=2, default=str))
    (run_dir / "versions.json").write_text(json.dumps(dict(all_versions(), started=time.strftime(
        "%Y-%m-%d %H:%M:%S")), indent=2))
    log.info("%s: %s", stage, run_dir)
