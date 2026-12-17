"""kind "surfaces": public CTs segmented into lobes and trees (one folder of .vtk surfaces per patient, the
CT beside), two lungs per patient (GNN_PLAN.md 3.1).

Per patient and side:
    <setups_dir>/<lung_id>/inputs/lung_<side>.vtk   the lung surface: union of its lobes (merge_lobes)
    <setups_dir>/<lung_id>/inputs/merge.json        volumes of the lobes and of the union, the smoothing used
    <setups_dir>/<lung_id>/eurelaps_config.json     the template with this lung's paths (inflated lung only)
    <setups_dir>/<lung_id>/...                      the eurelaps_lung output_dir: ct, geometry, hilum, fem/setup
then prepare_lung (lungs/<lung_id>/). The union is closed at merge_closing_mm; when the geometry step refuses it,
at each merge_closing_retry_mm in turn (merge.json: the closing used, the rejected ones). A lung already merged /
set up with the same merge settings is reused; with other settings the merge, the eurelaps_lung steps and
lungs/<lung_id>/ are redone.
"""

import glob
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def merge_lobes(paths, out, spacing_mm=1.0, closing_mm=5.0, sigma_vox=1.0):
    """The lung surface from its lobe surfaces (LPS): union of their masks on a grid of spacing_mm, closed
    with a ball of closing_mm (the gaps along the fissures), holes filled, largest component, smoothed
    (Gaussian of sigma_vox voxels), isosurface 0.5 -> out (.vtk, LPS). Returns the volumes [mL]."""
    import itk
    from scipy import ndimage
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

    from eurelaps_lung import vtk_mesh as vm
    from eurelaps_lung.data_io import read_surface, write_surface
    from eurelaps_lung.raster import geometry, grid_around, rasterize

    lobes = [read_surface(p, "LPS") for p in paths]
    ref = grid_around(lobes, np.full(3, float(spacing_mm)), closing_mm + 4 * spacing_mm)
    origin, spacing, _, size = geometry(ref)
    mask = np.zeros(tuple(size[::-1]), bool)                     # [k, j, i]
    for s in lobes:
        mask |= itk.array_from_image(rasterize(s, ref)) > 0.5
    r = closing_mm / spacing_mm
    n = int(np.ceil(r))
    zz, yy, xx = np.mgrid[-n:n + 1, -n:n + 1, -n:n + 1]
    mask = ndimage.binary_closing(mask, structure=(xx ** 2 + yy ** 2 + zz ** 2) <= r * r)
    mask = ndimage.binary_fill_holes(mask)
    lab, n_comp = ndimage.label(mask)
    if n_comp > 1:
        mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    field = ndimage.gaussian_filter(mask.astype(np.float32), sigma_vox)
    img = vtkImageData()
    img.SetDimensions(*[int(v) for v in size])
    img.SetOrigin(*[float(v) for v in origin])
    img.SetSpacing(*[float(v) for v in spacing])
    img.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(field).ravel(), deep=1))
    fe = vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.5)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOff()
    fe.Update()
    surf = vm.largest_component(vm.clean(vm.Surface.from_vtk(fe.GetOutput())))
    if vm.bad_edges(surf):
        raise ValueError("%s: the merged lung surface is not closed" % out)
    write_surface(surf, out, "LPS")
    v_lobes = sum(vm.volume(s) for s in lobes) / 1000.0
    v = vm.volume(surf) / 1000.0
    rep = dict(lobes=[str(p) for p in paths], volume_lobes_mL=round(v_lobes, 1), volume_mL=round(v, 1),
               volume_ratio=round(v / v_lobes, 4), components_before=int(n_comp), points=int(surf.n_points),
               spacing_mm=spacing_mm, closing_mm=closing_mm, sigma_vox=sigma_vox)
    log.info("%s: %d lobes %.0f mL -> lung %.0f mL (x%.3f), %d components (largest kept)", Path(out).name, len(paths),
             v_lobes, v, v / v_lobes, n_comp)
    return rep


def lung_config(template, patient_dir, setup, inflated, structures, ct, name):
    """The eurelaps_lung config of one lung: the template with absolute paths (data_dir = the patient's
    surfaces, output_dir = its setup folder), the merged lung as the inflated one, no collapsed lung."""
    raw = {k: v for k, v in json.loads(Path(template).read_text()).items() if k != "_how"}
    raw.update(patient=name, data_dir=str(patient_dir), output_dir=str(setup), steps=[])
    inp = {k: v for k, v in raw.get("inputs", {}).items() if k.startswith("_")}
    inp.update(inflated=str(inflated), collapsed=None, structures=dict(structures),
               ct=None if ct is None else str(ct))
    raw["inputs"] = inp
    return raw


def structure_files(structures, patient_dir, patient):
    """{tree: absolute path}: "{patient}" replaced; a relative path is in the patient's surface folder (an
    absolute one elsewhere, e.g. VeScan's cut trees: <results>/{patient}/final_export_<tree>/clipped_surface.vtk)."""
    return {k: str(Path(patient_dir) / f.replace("{patient}", patient)) for k, f in structures.items()}


def lungs_of(ds):
    """[(lung_id, patient, side, patient_dir)] of a kind-"surfaces" dataset, sorted."""
    s = ds.surfaces
    root = ds.path(s.root)
    dirs = sorted({Path(d) for pat in s.patients for d in glob.glob(str(root / pat)) if Path(d).is_dir()})
    if not dirs:
        log.warning("no patient folder matches %s in %s", s.patients, root)
    return [("%s_%s_%s" % (ds.name, d.name, side), d.name, side, d) for d in dirs for side in s.sides]


def closings(s):
    """The closing radii tried in turn: merge_closing_mm, then merge_closing_retry_mm when the geometry step fails."""
    return [s.merge_closing_mm] + list(s.merge_closing_retry_mm)


def merge_is_current(merge_file, lung, s):
    """merge.json and the surface are there and were made with the dataset's merge settings: its spacing and sigma,
    a closing of closings(s) with the ones before it rejected by the geometry step."""
    if not (merge_file.is_file() and lung.is_file()):
        return False
    old = json.loads(merge_file.read_text())
    tries = closings(s)
    if old.get("spacing_mm") != s.merge_spacing_mm or old.get("sigma_vox") != s.merge_sigma_vox:
        return False
    if old.get("closing_mm") not in tries:
        return False
    k = tries.index(old["closing_mm"])
    return [r.get("closing_mm") for r in old.get("rejected", [])] == tries[:k]


def merged_lung(lobes, lung, merge_file, s, closing_mm, rejected):
    """The lung surface: the union of the lobes (merge_lobes) closed at closing_mm, reused when merge.json says it
    was made so. rejected: the closings the geometry step refused before ({closing_mm, error}), kept in
    merge.json. Returns the merge report."""
    if merge_file.is_file() and lung.is_file():
        old = json.loads(merge_file.read_text())
        if (old.get("spacing_mm"), old.get("closing_mm"), old.get("sigma_vox")) == (
                s.merge_spacing_mm, closing_mm, s.merge_sigma_vox):
            old["rejected"] = rejected
            merge_file.write_text(json.dumps(old, indent=2))
            return old
    missing = [str(p) for p in lobes if not p.is_file()]
    if missing:
        raise FileNotFoundError("lobes missing: %s" % ", ".join(missing))
    rep = merge_lobes(lobes, lung, s.merge_spacing_mm, closing_mm, s.merge_sigma_vox)
    rep["rejected"] = rejected
    merge_file.write_text(json.dumps(rep, indent=2))
    return rep


def surface_lung(ds, lung_id, patient, side, pdir):
    """One lung of a kind-"surfaces" dataset (a run_lungs task): merge, eurelaps config, prepare_lung."""
    from eurelaps_lung.config import load_config

    from . import StepFailed, lung_paths, model_overrides, prepare_lung
    s = ds.surfaces
    out, setups = ds.path(ds.output_dir), ds.path(s.setups_dir)
    setup = setups / lung_id
    lung = setup / "inputs" / ("lung_%s.vtk" % side)
    merge_file = setup / "inputs" / "merge.json"
    ct = ds.path(s.ct.replace("{patient}", patient)) if s.ct else None
    if ct is not None and not ct.is_file():
        raise FileNotFoundError("CT missing: %s" % ct)
    structures = structure_files(s.structures, pdir, patient)
    for k, f in structures.items():
        if not Path(f).is_file():
            raise FileNotFoundError("%s missing: %s" % (k, f))
    setup.mkdir(parents=True, exist_ok=True)
    cfg_file = setup / "eurelaps_config.json"
    raw = lung_config(ds.path(s.template), pdir, setup, lung, structures, ct, "%s_%s" % (patient, side))
    cfg_file.write_text(json.dumps(raw, indent=2))
    ov = model_overrides(ds.model, structures) + [o.replace("{patient}", patient).replace("{side}", side)
                                                     for o in s.overrides]
    cfg = load_config(cfg_file, ov)
    tries, rejected = closings(s), []
    if merge_file.is_file() and not merge_is_current(merge_file, lung, s):
        log.info("%s: merged with other settings (%s): merge, eurelaps_lung steps and the prepared lung redone",
                 lung_id, merge_file)
        for f in [cfg.setup_dir / "problem.npz"] + list(lung_paths(out / lung_id).values()):
            f.unlink(missing_ok=True)
    elif merge_file.is_file():                        # current: go on from the closing it was made with
        old = json.loads(merge_file.read_text())
        rejected = old.get("rejected", [])
        tries = tries[tries.index(old["closing_mm"]):]
    meta = dict(lung_id=lung_id, patient_id="%s/%s" % (ds.name, patient), dataset=ds.name, scanner=None, side=side,
                tags=ds.tags_of(lung_id, patient))
    for k, closing in enumerate(tries):
        merge = merged_lung([pdir / f for f in s.lobes[side]], lung, merge_file, s, closing, rejected)
        try:
            return prepare_lung(cfg_file, ov, out / lung_id, meta, s.steps, ds.sign_check,
                                extra=dict(merge=merge, patient_dir=str(pdir)))
        except StepFailed as e:
            if e.step != "geometry" or k == len(tries) - 1:
                raise
            log.warning("%s: the geometry step refused the lobe union closed at %g mm (%s): closed at %g mm",
                        lung_id, closing, e, tries[k + 1])
            rejected = rejected + [dict(closing_mm=closing, error=str(e))]
            merge_file.unlink()                         # its surface is redone


def run(ds, only, run_dir=None, workers=1):
    """Every lung of a kind-"surfaces" dataset (only: lung or patient ids); run_dir: the progress files and the
    logs; workers: lungs at a time."""
    from . import run_lungs
    items = [x for x in lungs_of(ds) if not only or x[0] in only or x[1] in only]
    tasks = [(lung_id, surface_lung, (ds, lung_id, patient, side, pdir)) for lung_id, patient, side, pdir in items]
    return run_lungs(ds.name, tasks, run_dir, workers)
