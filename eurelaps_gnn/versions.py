"""Versions of everything a result depends on: stored with every cache generation, prepared lung and
checkpoint, and compared where a mix would be silent (GNN_PLAN.md 14)."""

import hashlib
import platform
import subprocess
from pathlib import Path


def _git(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "-uno"], capture_output=True,
                               text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def file_hash(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def rules_hash():
    """Hash of the rule file eurelaps_lung uses (rules.json or $EURELAPS_RULES)."""
    import json
    from eurelaps_lung import calibration
    return hashlib.sha256(json.dumps(calibration.load_rules(), sort_keys=True).encode()).hexdigest()[:16]


def fem_versions():
    """What decides a FEM result: eurelaps_lung's version (+ git commit when editable) and its rules."""
    import eurelaps_lung
    root = Path(eurelaps_lung.__file__).resolve().parent.parent
    return dict(eurelaps_lung=eurelaps_lung.__version__, eurelaps_lung_git=_git(root), rules=rules_hash())


def all_versions():
    import numpy
    import eurelaps_gnn
    out = dict(eurelaps_gnn=eurelaps_gnn.__version__,
               eurelaps_gnn_git=_git(Path(eurelaps_gnn.__file__).resolve().parent.parent),
               python=platform.python_version(), numpy=numpy.__version__)
    out.update(fem_versions())
    try:
        import torch
        out["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import physicsnemo
        out["physicsnemo"] = physicsnemo.__version__
    except ImportError:
        pass
    return out
