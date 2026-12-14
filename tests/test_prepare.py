"""prepare kind "surfaces" (public CTs: lobes + trees per patient): the lobe union, and one lung end to end with
karl04's left lung as a public patient (its CT shows the left lung inflated: the ct step in inflated mode).
The full lung runs the eurelaps_lung steps ct, geometry, hilum, fem_setup (~1-3 min), kept in tests/.tmp."""

import json
import shutil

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
        surfaces=dict(root=str(PUBLIC / "surfaces"), ct=str(CT), sides=["left"],
                      template=str(LC / "configs/templates/new_patient.json"),
                      overrides=["physics.emphysema=false", "fem_setup.mesh_size_mm=10.0", "solver.device=cpu"],
                      setups_dir=str(PUBLIC / "setups"))), "ds")


def test_config_checks():
    from eurelaps_gnn.config import DatasetConfig, build
    for bad in (dict(kind="surfaces"), dict(kind="eurelaps_configs", surfaces=dict(root="r", template="t", setups_dir="s")),
                dict(kind="surfaces", surfaces=dict(root="r", template="t", setups_dir="s", sides=["up"])),
                dict(kind="surfaces", surfaces=dict(root="r", template="t", setups_dir="s", spacing=1))):
        try:
            build(DatasetConfig, bad, "ds")
            raise AssertionError("accepted: %s" % bad)
        except ValueError:
            pass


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
    lung = json.loads((folder / "lung.json").read_text())
    assert lung["inputs"]["collapsed"] is None and lung["fem_setup"]["mesh_size_mm"] == 10.0
    return "%d nodes, %d tets, rho %.0f kg/m3, LAA950 %.1f %%, phi %.3f, sign check %s s" % (
        rep["nodes"], rep["tets"], rep["ct_density"], rep["ct_emphysema"] or 0, rep["phi"], rep.get("sign_check_s"))


def test_accurate_model_refused():
    """A lung with a structure of its own material (eurelaps_lung's accurate model) is refused: the GNN covers the
    fast model only (data/static.require_fast)."""
    from eurelaps_lung.config import load_config
    from eurelaps_gnn.data.static import require_fast
    if not (LC / "configs/karl04.json").is_file():
        raise Skip("no karl04 config")
    base = ["data_dir=%s" % SRC, "output_dir=%s" % (TMP / "accurate")]
    assert require_fast(load_config(LC / "configs/karl04.json", base), "fast").model == "fast"
    for rep in ("fraction", "conforming"):
        cfg = load_config(LC / "configs/karl04.json", base + [
            'inputs.airways="lung_airways.vtk"', 'physics.materials.airways={"E_ratio": 5.0, "nu": 0.3}',
            'fem_setup.structures={"representation": "%s"}' % rep])
        try:
            require_fast(cfg, rep)
            raise AssertionError("accurate model (%s) accepted" % rep)
        except ValueError as e:
            assert "fast model only" in str(e)


def test_failed_step_does_not_stop_the_dataset():
    """eurelaps_lung's run_steps exits (sys.exit) on a failed step: that lung fails, the next ones are prepared."""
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

    def failing(cfg, steps):
        raise SystemExit(1)
    with mock.patch.object(runner, "run_steps", failing):
        done, failed = prepare.run(ds)
    assert [f["lung_id"] for f in failed] == ["pub_P000_left"] and "steps" in failed[0]["error"], failed
    assert [d["lung_id"] for d in done] == ["pub_P001_left"], done
    shutil.rmtree(p2)
    shutil.rmtree(PUBLIC / "setups" / "pub_P000_left", ignore_errors=True)


def test_merge_fallback_to_more_smoothing():
    """A merged surface the geometry step would reject is merged again with more smoothing (merge_sigma_retry);
    the sigma used and the rejected ones are in merge.json (the real case: spie_aapm BE002 left, sigma 1.5)."""
    need_inputs()
    from unittest import mock
    from eurelaps_lung.config import load_config
    from eurelaps_gnn.prepare import surfaces
    ds = dataset()
    s = ds.surfaces
    s.merge_sigma_retry = [1.5, 2.0]
    work = TMP / "fallback"
    lung, merge_file = work / "lung_left.vtk", work / "merge.json"
    shutil.rmtree(work, ignore_errors=True)
    cfg = load_config(LC / "configs/templates/new_patient.json",
                      ["data_dir=%s" % SRC, "output_dir=%s" % work, "inputs.inflated=%s" % lung] + s.overrides)
    answers = iter(["not watertight (3 bad edges)", None])
    with mock.patch.object(surfaces, "geometry_problem", lambda cfg, surface: next(answers)):
        rep = surfaces.merged_lung([SRC / f for f in LEFT], lung, merge_file, s, cfg)
    assert rep["sigma_vox"] == 1.5 and [r["sigma_vox"] for r in rep["rejected"]] == [1.0], rep
    assert json.loads(merge_file.read_text())["sigma_vox"] == 1.5
    with mock.patch.object(surfaces, "geometry_problem", lambda cfg, surface: "still bad"):
        try:
            surfaces.merged_lung([SRC / f for f in LEFT], lung, merge_file, s, cfg)
            raise AssertionError("no accepted merge, no error")
        except RuntimeError as e:
            assert "sigma [1.0, 1.5, 2.0]" in str(e), e
    assert surfaces.geometry_problem(cfg, lung) is None           # the real check on a good surface
    return "sigma 1.0 rejected -> 1.5 used"


if __name__ == "__main__":
    helpers.run(globals())
