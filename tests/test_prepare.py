"""prepare kind "surfaces" (public CTs: lobes + trees per patient): the lobe union, and one lung end to end with
karl04's left lung as a public patient (its CT shows the left lung inflated: the ct step in inflated mode).
The full lung runs the eurelaps_lung steps ct, geometry, hilum, fem_setup (~1-3 min), kept in tests/.tmp."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import helpers
from helpers import LC, TMP, Skip

SRC = LC / "Input_Data/karl04"
CT = LC / "Input_CT/karl04.nii"
LEFT = ["lung_upper_lobe_left.vtk", "lung_lower_lobe_left.vtk"]
TREES = ["lung_airways.vtk", "lung_arteries.vtk", "lung_veins.vtk"]
PUBLIC = TMP / "public"


def need_inputs():
    if not all((SRC / f).is_file() for f in LEFT + TREES) or not CT.is_file():
        raise Skip("no karl04 surfaces / CT in %s" % LC)


def test_merge_lobes():
    """The union of the left lobes: closed, one component, the lobes' volume (+ the fissure gaps), the lobes'
    extent (their main components: detached specks are dropped)."""
    need_inputs()
    from eurelaps_lung import vtk_mesh as vm
    from eurelaps_lung.data_io import read_surface
    from eurelaps_gnn.prepare.surfaces import merge_lobes
    out = TMP / "merge" / "lung_left.vtk"
    rep = merge_lobes([SRC / f for f in LEFT], out)
    s = read_surface(out, "LPS")
    assert vm.bad_edges(s) == 0 and vm.n_components(s) == 1
    assert 0.98 < rep["volume_ratio"] < 1.08, rep
    lobes = [vm.largest_component(read_surface(SRC / f, "LPS")) for f in LEFT]   # karl04's lobes carry specks
    lo = np.min([l.points.min(0) for l in lobes], 0)
    hi = np.max([l.points.max(0) for l in lobes], 0)
    assert np.all(np.abs(s.points.min(0) - lo) < 3.0) and np.all(np.abs(s.points.max(0) - hi) < 3.0)
    return "%.0f mL lobes -> %.0f mL (x%.3f)" % (rep["volume_lobes_mL"], rep["volume_mL"], rep["volume_ratio"])


def dataset():
    from eurelaps_gnn.config import DatasetConfig, build
    p = PUBLIC / "surfaces" / "P001"
    p.mkdir(parents=True, exist_ok=True)
    for f in LEFT + TREES:
        if not (p / f).exists():
            shutil.copy(SRC / f, p / f)
    (PUBLIC / "surfaces" / "not_a_patient.txt").write_text("")
    return build(DatasetConfig, dict(
        name="pub", kind="surfaces", output_dir=str(PUBLIC / "lungs"), sign_check=True,
        tags={"_comment": "a comment", "emphysema": ["P001"], "other": ["pub_P009_left"]},
        surfaces=dict(root=str(PUBLIC / "surfaces"), ct=str(CT), sides=["left"],
                      template=str(LC / "configs/templates/new_patient.json"),
                      overrides=["physics.emphysema=false", "fem_setup.mesh_size_mm=10.0", "solver.device=cpu"],
                      setups_dir=str(PUBLIC / "setups"))), "ds")


def test_config_checks():
    from eurelaps_gnn.config import DatasetConfig, build
    for bad in (dict(kind="surfaces"), dict(kind="eurelaps_configs", surfaces=dict(root="r", template="t", setups_dir="s")),
                dict(kind="surfaces", surfaces=dict(root="r", template="t", setups_dir="s", sides=["up"])),
                dict(kind="surfaces", surfaces=dict(root="r", template="t", setups_dir="s", spacing=1)),
                dict(kind="eurelaps_configs", tags={"emphysema": "P001"}),
                dict(kind="surfaces", surfaces=dict(root="r", template="t", setups_dir="s", merge_closing_retry_mm=[5.0]))):
        try:
            build(DatasetConfig, bad, "ds")
            raise AssertionError("accepted: %s" % bad)
        except ValueError:
            pass


def test_variant():
    """A variant goes into the lung ids and the prepare's folder, not into the patient (same split)."""
    from eurelaps_gnn.config import DatasetConfig, build
    ds = build(DatasetConfig, dict(name="pub", variant="g6"), "ds")
    assert (ds.lung_id("P1", "left"), ds.run_name) == ("pub_P1_left_g6", "pub_g6")
    ds = build(DatasetConfig, dict(name="pub"), "ds")
    assert (ds.lung_id("P1", "left"), ds.run_name) == ("pub_P1_left", "pub")
    for bad in ("a b", "a_b", "x/y"):
        try:
            build(DatasetConfig, dict(name="pub", variant=bad), "ds")
            raise AssertionError("accepted variant %r" % bad)
        except ValueError:
            pass


def test_structure_files():
    """A tree path: relative = in the patient's surface folder, absolute with {patient} = elsewhere (VeScan's cut trees)."""
    from eurelaps_gnn.prepare.surfaces import structure_files
    got = structure_files({"airways": "lung_airways.vtk",
                           "arteries": "/data/cl/{patient}/final_export_artery/clipped_surface.vtk"},
                          Path("/data/surf/P7"), "P7")
    assert got == {"airways": "/data/surf/P7/lung_airways.vtk",
                   "arteries": "/data/cl/P7/final_export_artery/clipped_surface.vtk"}, got


def test_surfaces_dataset():
    """One public-like lung end to end: merged surface, eurelaps config, setup, static.npz, report."""
    need_inputs()
    from eurelaps_gnn import prepare
    from eurelaps_gnn.prepare.surfaces import lungs_of
    ds = dataset()
    assert [x[:3] for x in lungs_of(ds)] == [("pub_P001_left", "P001", "left")]
    done, failed = prepare.run(ds)
    assert not failed, failed
    rep = done[0]
    folder = PUBLIC / "lungs" / "pub_P001_left"
    assert (folder / "static.npz").is_file()
    with np.load(folder / "static.npz") as d:
        info = json.loads(str(d["info"]))
    assert info["side"] == "left" and info["dataset"] == "pub" and info["patient_id"] == "pub/P001"
    assert rep["emphysema"] is False and 0.0 < rep["phi"] < 0.5, rep
    assert 50 < rep["ct_density"] < 500, rep["ct_density"]
    assert rep["merge"]["volume_ratio"] > 0.98 and rep["sign"] in (-1.0, 1.0)
    assert rep["tags"] == ["emphysema"], rep["tags"]                 # tagged by its patient id
    lung = json.loads((folder / "lung.json").read_text())
    assert lung["inputs"]["collapsed"] is None and lung["fem_setup"]["mesh_size_mm"] == 10.0
    return "%d nodes, %d tets, rho %.0f kg/m3, LAA950 %.1f %%, phi %.3f, sign check %s s" % (
        rep["nodes"], rep["tets"], rep["ct_density"], rep["ct_emphysema"] or 0, rep["phi"], rep.get("sign_check_s"))


def test_other_merge_settings_redone():
    """A setup merged with other settings than the dataset's (merge.json): merged again, its problem.npz and the
    prepared lung removed, so the eurelaps_lung steps and prepare_lung redo it; with the same settings it is reused."""
    need_inputs()
    from unittest import mock
    from eurelaps_gnn import prepare
    from eurelaps_gnn.prepare import surfaces
    test_surfaces_dataset()                            # P001 prepared (reused when it is there)
    ds = dataset()
    setup, folder = PUBLIC / "setups" / "pub_P001_left", PUBLIC / "lungs" / "pub_P001_left"
    merge_file, problem = setup / "inputs" / "merge.json", setup / "fem" / "setup" / "problem.npz"
    keep = [problem] + [folder / f for f in ("lung.json", "static.npz", "prepare_report.json")]
    saved = {f: f.read_bytes() for f in keep}
    seen = []

    def fake(cfg_file, ov, out, meta, steps, sign_check, extra):
        seen.append((problem.is_file(), (out / "static.npz").is_file(), extra["merge"]["closing_mm"]))
        return dict(lung_id=meta["lung_id"])
    try:
        with mock.patch.object(prepare, "prepare_lung", fake):
            surfaces.run(ds, None)                     # same settings: reused
            m = json.loads(merge_file.read_text())
            merge_file.write_text(json.dumps(dict(m, closing_mm=3.0)))
            surfaces.run(ds, None)                     # other settings: redone
    finally:
        for f, b in saved.items():
            f.write_bytes(b)
    assert seen == [(True, True, 5.0), (False, False, 5.0)], seen
    assert json.loads(merge_file.read_text())["closing_mm"] == 5.0
    return "closing 3 mm in merge.json -> merged again at 5 mm, setup and prepared lung redone"


def test_closing_fallback():
    """The geometry step refuses the union closed at 5 mm: closed at 3 mm (merge_closing_retry_mm), the steps run
    again; merge.json says 3 mm with 5 mm rejected; the next prepare reuses it (3 mm only). Another step failing:
    no fallback."""
    need_inputs()
    from unittest import mock
    from eurelaps_gnn import prepare
    from eurelaps_gnn.prepare import StepFailed, surfaces
    test_surfaces_dataset()                            # P001 prepared (reused when it is there)
    ds = dataset()
    setup = PUBLIC / "setups" / "pub_P001_left"
    merge_file = setup / "inputs" / "merge.json"
    keep = [merge_file, setup / "inputs" / "lung_left.vtk"]
    saved = {f: f.read_bytes() for f in keep}
    calls = []

    def fake(cfg_file, ov, out, meta, steps, sign_check, extra):
        calls.append(extra["merge"]["closing_mm"])
        if extra["merge"]["closing_mm"] == 5.0:
            raise StepFailed("geometry", "RuntimeError: remeshed surface is not watertight")
        return dict(lung_id=meta["lung_id"])

    def fake_ct(cfg_file, ov, out, meta, steps, sign_check, extra):
        calls.append(("ct", extra["merge"]["closing_mm"]))
        raise StepFailed("ct", "ValueError: no CT")
    try:
        with mock.patch.object(prepare, "prepare_lung", fake):
            done, failed = surfaces.run(ds, None)
            assert not failed and calls == [5.0, 3.0], (calls, failed)
            m = json.loads(merge_file.read_text())
            assert m["closing_mm"] == 3.0 and [r["closing_mm"] for r in m["rejected"]] == [5.0], m
            assert "not watertight" in m["rejected"][0]["error"]
            assert surfaces.merge_is_current(merge_file, setup / "inputs" / "lung_left.vtk", ds.surfaces)
            calls.clear()
            surfaces.run(ds, None)                     # reused: straight to 3 mm
            assert calls == [3.0], calls
        merge_file.write_bytes(saved[merge_file])
        (setup / "inputs" / "lung_left.vtk").write_bytes(saved[keep[1]])
        calls.clear()
        with mock.patch.object(prepare, "prepare_lung", fake_ct):
            done, failed = surfaces.run(ds, None)
        assert calls == [("ct", 5.0)] and failed[0]["step"] == "ct", (calls, failed)
    finally:
        for f, b in saved.items():
            f.write_bytes(b)
    return "5 mm refused by geometry -> 3 mm; reused at 3 mm; a ct failure: no fallback"


def _toy_lung(n, fail):
    """A run_lungs task for test_parallel_lungs (module level: the workers unpickle it)."""
    import logging
    import os
    import time
    logging.getLogger("eurelaps_gnn.toy").info("lung %d in process %d", n, os.getpid())
    time.sleep(0.5)
    if fail:
        from eurelaps_gnn.prepare import StepFailed
        raise StepFailed("geometry", "RuntimeError: not watertight")
    return dict(nodes=100 + n, ct_density=200.0, phi=0.2, pid=os.getpid())


def test_parallel_lungs():
    """--workers 2: two lungs at a time in processes of their own; results, failures, progress files and the
    lungs' own logs as with one."""
    import os
    import time
    from eurelaps_gnn.prepare import run_lungs
    run_dir = TMP / "parallel" / "_prepare" / "toy"
    shutil.rmtree(run_dir.parent.parent, ignore_errors=True)
    tasks = [("toy_%d" % n, _toy_lung, (n, n == 2)) for n in range(4)]
    t0 = time.time()
    done, failed = run_lungs("toy", tasks, run_dir, workers=2)
    dt = time.time() - t0
    assert sorted(d["nodes"] for d in done) == [100, 101, 103], done
    assert failed == [dict(lung_id="toy_2", step="geometry", error="geometry: RuntimeError: not watertight")], failed
    assert len({d["pid"] for d in done}) >= 2 and os.getpid() not in {d["pid"] for d in done}, done
    p = json.loads((run_dir / "progress.json").read_text())
    assert (p["done"], p["ok"], p["failed"], p["running"], p["workers"]) == (4, 3, 1, [], 2), p
    assert "lung 3 in process" in (run_dir / "logs" / "lungs" / "toy_3.log").read_text()
    assert "StepFailed" in (run_dir / "logs" / "lungs" / "toy_2.log").read_text()
    return "4 lungs, 2 workers, %.1f s (process start included)" % dt


def test_conforming_model_refused():
    """A lung whose trees are tets of their own (eurelaps_lung's conforming model) is refused; the fraction model
    (per-tet stiffness on the standard mesh) is covered (data/static.require_supported; tests/test_fraction.py)."""
    from eurelaps_lung.config import load_config
    from eurelaps_gnn.data.static import model_of, require_supported
    if not (LC / "configs/karl04.json").is_file():
        raise Skip("no karl04 config")
    base = ["data_dir=%s" % SRC, "output_dir=%s" % (TMP / "accurate")]
    assert model_of(require_supported(load_config(LC / "configs/karl04.json", base), "fast")) == "fast"
    for rep in ("fraction", "conforming"):
        cfg = load_config(LC / "configs/karl04.json", base + [
            'inputs.airways="lung_airways.vtk"', 'physics.materials.airways={"E_ratio": 5.0, "nu": 0.3}',
            'fem_setup.structures={"representation": "%s"}' % rep])
        try:
            require_supported(cfg, rep)
            assert rep == "fraction", "conforming accepted"
        except ValueError as e:
            assert rep == "conforming" and "fast and fraction models only" in str(e), e


def test_failed_step_does_not_stop_the_dataset():
    """eurelaps_lung's run_steps exits (sys.exit) on a failed step: that lung fails with the step and its error,
    the next ones are prepared; the progress files (progress.json / .tsv) and scripts/prepare_status.py say so."""
    need_inputs()
    from unittest import mock
    from eurelaps_gnn import prepare
    test_surfaces_dataset()                            # P001 prepared (reused when it is there)
    ds = dataset()
    p2 = PUBLIC / "surfaces" / "P000"                  # sorted first, its setup not built: run_steps is called
    p2.mkdir(parents=True, exist_ok=True)
    for f in LEFT + TREES:
        if not (p2 / f).exists():
            shutil.copy(SRC / f, p2 / f)
    import eurelaps_lung.runner as runner

    def failing(cfg, steps):                           # as run_steps does it: sys.exit inside the except
        try:
            raise ValueError("remeshed surface is not watertight\nmore lines")
        except ValueError:
            sys.exit(1)
    run_dir = TMP / "status" / "_prepare" / "pub"       # as main_prepare.py puts it: <output_dir>/_prepare/<dataset>
    shutil.rmtree(run_dir, ignore_errors=True)
    with mock.patch.object(runner, "run_steps", failing):
        done, failed = prepare.run(ds, None, run_dir)
    assert [f["lung_id"] for f in failed] == ["pub_P000_left"], failed
    assert failed[0]["step"] == "ct" and failed[0]["error"] == "ct: ValueError: remeshed surface is not watertight", failed
    assert [d["lung_id"] for d in done] == ["pub_P001_left"], done
    p = json.loads((run_dir / "progress.json").read_text())
    assert (p["total"], p["done"], p["ok"], p["failed"], p["finished"]) == (2, 2, 1, 1, True), p
    rows = [r.split("\t") for r in (run_dir / "progress.tsv").read_text().splitlines()]
    assert [r[1:4] for r in rows[1:]] == [["pub_P000_left", "failed", "ct"], ["pub_P001_left", "ok", ""]], rows
    status = subprocess.run([sys.executable, str(helpers.ROOT / "scripts/prepare_status.py"), str(TMP / "status")],
                            capture_output=True, text=True)
    out = status.stdout
    assert status.returncode == 0 and "finished" in out and "2/2" in out, out + status.stderr
    assert "pub_P000_left" in out and "remeshed surface is not watertight" in out and "pub_P001_left" not in out, out
    shutil.rmtree(p2)
    shutil.rmtree(PUBLIC / "setups" / "pub_P000_left", ignore_errors=True)


if __name__ == "__main__":
    helpers.run(globals())
