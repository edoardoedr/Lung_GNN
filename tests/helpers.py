"""Shared test helpers: the runner (pytest-compatible files, run without pytest:
`/opt/miniconda3/envs/lungfem/bin/python tests/<file>.py`) and the fixtures on a real lung.

The real-lung fixtures use karl04 of campaign v3 in the lung_collapse repository (results/FEM_v3/karl04: its
setup, 1185 nodes), prepared twice under two test patients (test_a, test_b: same geometry) so that splits and
validation have something to work with. Only to test the code: the cohort is never training data. The
repository is found at $LUNG_COLLAPSE or ../lung_collapse; without it those tests are skipped.
"""

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LC = Path(os.environ.get("LUNG_COLLAPSE", ROOT.parent / "lung_collapse"))
# karl04's campaign-v3 output folder and its surfaces; on the server (no results/ in the clone):
#   GNN_TEST_CASE=/home/jovyan/Dataset_Lungs/HD_dataset/FEM_v3_HD/karl04
#   GNN_TEST_DATA=/home/jovyan/Dataset_Lungs/HD_dataset/vtk_surfaces_HD/karl04
CASE = Path(os.environ.get("GNN_TEST_CASE", LC / "results/FEM_v3/karl04"))
DATA = Path(os.environ.get("GNN_TEST_DATA", LC / "Input_Data/karl04"))
# The FEM of the fixtures: cpu (default) = float64 + SciPy, the same on every machine; GNN_TEST_DEVICE=cuda (the
# server: a shared, loaded CPU is too slow for max_solve_s) = the platform's GPU defaults (cuDSS). It is written
# into the test lungs' lung.json, so each device has its own fixture folder.
DEVICE = os.environ.get("GNN_TEST_DEVICE", "cpu")
if DEVICE not in ("cpu", "cuda"):
    raise ValueError("GNN_TEST_DEVICE: cpu | cuda")
TMP = ROOT / "tests" / (".tmp" if DEVICE == "cpu" else ".tmp_" + DEVICE)
LUNG_OVERRIDES = ["data_dir=%s" % DATA, "output_dir=%s" % CASE] + (
    ["solver.device=cpu", "solver.dtype=float64", "solver.linear_solver=scipy"] if DEVICE == "cpu"
    else ["solver.device=cuda"])
LUNGS = TMP / "lungs"
CACHE = TMP / "cache"
GEN = dict(frames=3, max_solve_s=120, seed=0)
GEN_NAME = "gen_test"
N_RUNS = 4                      # per test lung


try:                                                    # under pytest a Skip is a pytest skip
    import pytest
    Skip = pytest.skip.Exception
except ImportError:
    class Skip(Exception):
        pass


def have_case():
    return (CASE / "fem/setup/problem.npz").is_file()


def need_case():
    if not have_case():
        raise Skip("no %s" % CASE)


def prepared_lungs():
    """{lung_id: folder} of the two test lungs (prepared once, kept in tests/.tmp)."""
    need_case()
    from eurelaps_gnn import prepare
    a = LUNGS / "test_a"
    if not (a / "static.npz").is_file():
        prepare.prepare_lung(LC / "configs/karl04.json", LUNG_OVERRIDES, a,
                             dict(lung_id="test_a", patient_id="test/a", dataset="test"))
    b = LUNGS / "test_b"
    if not (b / "static.npz").is_file():                    # the same lung as another patient
        shutil.copytree(a, b, dirs_exist_ok=True)
        with np.load(b / "static.npz") as d:
            arr = {k: d[k] for k in d.files}
        info = json.loads(str(arr["info"]))
        info.update(lung_id="test_b", patient_id="test/b", dataset="test2")
        arr["info"] = np.array(json.dumps(info))
        np.savez_compressed(b / "static.npz", **arr)
        rep = json.loads((b / "prepare_report.json").read_text())
        rep.update(lung_id="test_b", patient_id="test/b", dataset="test2")
        (b / "prepare_report.json").write_text(json.dumps(rep, indent=2))
    return {"test_a": a, "test_b": b}


def cache_with_runs():
    """The test cache generation with N_RUNS runs per test lung (solved once, in this process)."""
    from eurelaps_gnn.config import GenerateConfig, build
    from eurelaps_gnn.data.cache import Cache
    from eurelaps_gnn.generate.worker import Generator
    lungs = prepared_lungs()
    cache = Cache(CACHE, GEN_NAME, dict(GEN), lungs)
    g = None
    for lung_id in lungs:
        for seed in range(N_RUNS):
            if seed in cache.done_seeds(lung_id):
                continue
            if g is None:
                g = Generator(build(GenerateConfig, dict(GEN), "g"), lungs)
            arrays, params = g.run(lung_id, seed)
            cache.write_run(lung_id, seed, arrays, params, "fixture")
            cache.refresh()
    return cache, lungs


def run(namespace):
    """Run the test_* functions of a module; exit 1 on a failure."""
    tests = [(k, v) for k, v in namespace.items() if k.startswith("test_") and callable(v)]
    failed = skipped = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            msg = fn()
            print("PASS %-40s %6.1f s %s" % (name, time.time() - t0, msg or ""))
        except Skip as e:
            skipped += 1
            print("SKIP %-40s %s" % (name, e))
        except Exception:
            failed += 1
            print("FAIL %s" % name)
            traceback.print_exc()
    print("%d passed, %d failed, %d skipped" % (len(tests) - failed - skipped, failed, skipped))
    sys.exit(1 if failed else 0)
