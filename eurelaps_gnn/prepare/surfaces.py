"""kind "surfaces": public CTs segmented into lobes and trees (one folder of .vtk surfaces per patient, the
CT beside), two lungs per patient (GNN_PLAN.md 3.1).

Per patient and side:
    <setups_dir>/<lung_id>/inputs/lung_<side>.vtk   the lung surface: union of its lobes (merge_lobes)
    <setups_dir>/<lung_id>/inputs/merge.json        volumes of the lobes and of the union, the smoothing used and
                                                    the rejected ones (geometry_problem, merged_lung)
    <setups_dir>/<lung_id>/eurelaps_config.json     the template with this lung's paths (inflated lung only)
    <setups_dir>/<lung_id>/...                      the eurelaps_lung output_dir: ct, geometry, hilum, fem/setup
then prepare_lung (lungs/<lung_id>/). A lung already merged / set up is reused.
"""

import glob
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def merge_lobes(paths, out, spacing_mm=1.0, closing_mm=3.0, sigma_vox=1.0):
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


def lungs_of(ds):
    """[(lung_id, patient, side, patient_dir)] of a kind-"surfaces" dataset, sorted."""
    s = ds.surfaces
    root = ds.path(s.root)
    dirs = sorted({Path(d) for pat in s.patients for d in glob.glob(str(root / pat)) if Path(d).is_dir()})
    if not dirs:
        log.warning("no patient folder matches %s in %s", s.patients, root)
    return [("%s_%s_%s" % (ds.name, d.name, side), d.name, side, d) for d in dirs for side in s.sides]


def geometry_problem(cfg, surface):
    """Why eurelaps_lung's geometry step would reject this lung surface (its remesh with the config's geometry
    settings: watertight after ACVD, fillable by Netgen), None if it accepts it. Deterministic: the step itself
    then gives the same mesh."""
    from eurelaps_lung.data_io import read_surface
    from eurelaps_lung.surface_mesh import remesh
    try:
        remesh(read_surface(surface, space="LPS", input_space=cfg.geometry.input_space), cfg.geometry,
               check_volume_mesh=True)
    except RuntimeError as e:
        return str(e)
    return None


def merged_lung(lobes, lung, merge_file, s, cfg):
    """The lung surface the geometry step accepts: the union of the lobes with merge_sigma_vox, else with the
    next merge_sigma_retry (more smoothing: ACVD can leave a non-manifold edge on some surfaces, 2026-12-14
    spie_aapm BE002 left). A merge already on disk is reused when it is accepted. Returns the merge report,
    with the rejected attempts."""
    rejected = []
    for sigma in [s.merge_sigma_vox] + list(s.merge_sigma_retry):
        old = json.loads(merge_file.read_text()) if merge_file.is_file() and lung.is_file() else None
        if old is not None and old.get("sigma_vox") == sigma:
            rep = old
        else:
            missing = [str(p) for p in lobes if not p.is_file()]
            if missing:
                raise FileNotFoundError("lobes missing: %s" % ", ".join(missing))
            rep = merge_lobes(lobes, lung, s.merge_spacing_mm, s.merge_closing_mm, sigma)
        why = geometry_problem(cfg, lung)
        if why is None:
            rep["rejected"] = rejected
            merge_file.write_text(json.dumps(rep, indent=2))
            return rep
        log.warning("%s with sigma %.1f voxels: %s", lung.parent.parent.name, sigma, why)
        rejected.append(dict(sigma_vox=sigma, error=why))
        merge_file.write_text(json.dumps(dict(rep, rejected=rejected), indent=2))
    raise RuntimeError("no merge of the lobes accepted by the geometry step (sigma %s): %s"
                       % ([r["sigma_vox"] for r in rejected], rejected[-1]["error"]))


def run(ds, only, prepare_lung):
    """Every lung of a kind-"surfaces" dataset (only: lung or patient ids)."""
    from eurelaps_lung.config import load_config
    s = ds.surfaces
    out, setups = ds.path(ds.output_dir), ds.path(s.setups_dir)
    done, failed = [], []
    for lung_id, patient, side, pdir in lungs_of(ds):
        if only and lung_id not in only and patient not in only:
            continue
        try:
            setup = setups / lung_id
            lung = setup / "inputs" / ("lung_%s.vtk" % side)
            merge_file = setup / "inputs" / "merge.json"
            ct = ds.path(s.ct.replace("{patient}", patient)) if s.ct else None
            if ct is not None and not ct.is_file():
                raise FileNotFoundError("CT missing: %s" % ct)
            for k, f in s.structures.items():
                if not (pdir / f).is_file():
                    raise FileNotFoundError("%s missing: %s" % (k, pdir / f))
            setup.mkdir(parents=True, exist_ok=True)
            cfg_file = setup / "eurelaps_config.json"
            raw = lung_config(ds.path(s.template), pdir, setup, lung, s.structures, ct, "%s_%s" % (patient, side))
            cfg_file.write_text(json.dumps(raw, indent=2))
            ov = [o.replace("{patient}", patient).replace("{side}", side) for o in s.overrides]
            cfg = load_config(cfg_file, ov)
            if (cfg.setup_dir / "problem.npz").is_file() and merge_file.is_file():
                merge = json.loads(merge_file.read_text())            # set up already: its surface stays
            else:
                merge = merged_lung([pdir / f for f in s.lobes[side]], lung, merge_file, s, cfg)
            meta = dict(lung_id=lung_id, patient_id="%s/%s" % (ds.name, patient), dataset=ds.name, scanner=None,
                        side=side)
            done.append(prepare_lung(cfg_file, ov, out / lung_id, meta, s.steps, ds.sign_check,
                                     extra=dict(merge=merge, patient_dir=str(pdir))))
        except Exception as e:                                    # one bad lung does not stop the dataset
            log.exception("%s failed", lung_id)
            failed.append(dict(lung_id=lung_id, error=str(e)))
    return done, failed
