# NEXT

Status and to-do of the GNN surrogate. The milestones are those of `GNN_PLAN.md` 16 (in `lung_collapse`).

## Done (2026-12-11, first implementation; tests on the Mac, env lungfem)

- [x] M0a skeleton: config (extends, --set with list indices), registries, types, versions, runner, entry points
      `main_prepare.py`, `main_generate.py`, `main_train.py`; contract tests looping over the registries.
- [x] Prepare from eurelaps_lung configs (`kind: eurelaps_configs`): lung.json, static.npz, report (sign check).
- [x] Generator: Sobol sampling per lung, reused solver = fresh solver, worker processes, cache with claims and
      reuse rules (M2 on the Mac: karl04 only, server throughput not measured).
- [x] Dataset / DataLoader (GNN_PLAN.md 5b): sources online / cache / loads, descriptors, fixed validation set,
      split by patient, mirror (off by default), normaliser.
- [x] Features v1 = LoadModel bit for bit (6 cases); the mirrored frame is an equilibrium of the mirrored problem.
- [x] Losses `data_mse`, `physics_residual` (Jacobi, barrier floor, inverted graphs skipped), `admissibility`;
      metrics; composite loss with schedules (M4 on FEM frames: float64 9.7e-7 mm, float32 1.3e-6 mm).
- [x] Trainer: epochs of fixed size, validation, checkpoints, resume, metrics.csv, data_seen.jsonl.
- [x] Loss balancers `relobralo`, `softadapt` (rewritten from PhysicsNeMo-Sym, `loss.balance`, state in the
      checkpoint), optimiser `"module:Class"` + `optim.params`, gradient norm logged, random states in the
      checkpoint; `configs/train/exp2_relobralo.json`.
- [x] Two float32 bugs of `eurelaps_lung.fem.torch_physics` fixed in lung_collapse (wall field origin vs centred
      coordinates; stencil leaving the grid) with tests there (`test_float32`, `test_wall_field_out_of_grid`).
- [x] Prepare kind `surfaces` (2026-12-12): public CTs as TotalSegmentator lobe / tree `.vtk` per patient; the lung
      = union of its lobes (masks, closing 5 mm, largest component); a config per side from lung_collapse's
      `configs/templates/new_patient.json`; tested on karl04's left lobes + CT (`tests/test_prepare.py`). Replaces
      the planned kind `labelmaps` (GNN_PLAN.md 3.1 still names it).

- [x] Prepare M1 on the server (2026-12-13/14): spie_aapm BE001, BE002, BE006, BE007, BE010 = 10 lungs. 9 at once
      (550-1140 nodes, rho 145-235 kg/m3, phi 0.14-0.22, lobe union x1.000-1.001, sign +1, sign check ~1.5 s on
      the GPU); BE002 left rejected by the geometry step (ACVD non-manifold edge at 480 ... 434 clusters) -> fixed
      in eurelaps_lung's remesh retries (after 0.6.2: more clusters, then fewer; BE002 left passes at 458). `run_steps`' sys.exit no longer stops a
      dataset. `scripts/qc_lungs.py` flags lungs to look at.

## Decided (2026-12-12)

- eurelaps_lung 0.6.2 (tags v0.6.0-v0.6.2, 2026-12-13), pinned in pyproject.toml. What changed for the GNN: the
  accurate model (airway / vessel trees with a material of their own, `conforming` or `fraction`), not used: the
  public lungs come from the new-patient template (fast model), and `data/static.require_fast` refuses an accurate
  lung in prepare, the generator and the store; `problem.npz` has `tet_label`; `CollapseResidual` takes
  `structure_fraction`; solver defaults (Apple Accelerate LU, `newton_reuse` 0.8 only with it on >= 30k free
  dofs: never on our 10 mm lungs, never on the server). The whole suite passes on 0.6.2 with the same numbers;
  `tests/.tmp` rebuilt. A cache generation records the version: none built on an older one.

- Training data: the IDC datasets on the server (`Dataset_Lungs/IDC_dataset`): spie_aapm_lung_ct_challenge (51
  patients), nsclc_radiogenomics (16), anti_pd_1_lung (1) = 68 patients, 136 lungs; `configs/datasets/idc_*.json`.
- Emphysema: no, for every public lung (`physics.emphysema=false`).
- Mesh: 10 mm (v3, the rules' calibration) to start.
- PhysicsNeMo 2.3.0 (latest, 2026-11-21; PyG backend only), training env `lunggnn` (conda, `env/`): built on the
  server 2026-12-12 (driver 535, A100 MIG 3g.40gb), `env/check_env.py` and `tests/test_models.py` pass there
  (2026-12-14: mgn_physicsnemo runs for the first time; MGN 15 x 128 on 16 graphs x 1200 nodes: 0.48 s / step,
  16.4 GB; torchvision must come from the cu129 index with torch; the test fixtures with `GNN_TEST_DEVICE=cuda`).

## Open decisions (the user's; GNN_PLAN.md M0)

- [ ] Sampling ranges: the q0 box [0.1, 1.5] is provisional (check on the first prepared public lungs).

## To do

- [ ] spie_aapm BE002: both lungs ~0.9-1.0 L, rho 400-450 kg/m3, LAA950 0 %, phi 0.38-0.43: an expiration-like CT
      (or consolidation): look at it in Slicer; exclude the patient (data.exclude) unless the CT is a normal
      inspiration. The user decides the QC thresholds after `scripts/qc_lungs.py` on all 136 lungs.

- [ ] eurelaps_lung's remesh retries + Netgen crash check (2026-12-14, in lung_collapse, not released): tag it
      (0.6.3?), move the pin in `pyproject.toml`, `git pull` the server's lung_collapse and Lung_GNN clones.
- [ ] Server: the IDC datasets with `merge_closing_mm` 5 mm, fallback 3 mm (decided 2026-12-14). First prepare
      (closing 3 mm, old remesh): 114 / 136, 22 failed. Closing 5 mm, new remesh: spie_aapm 95 / 102, 7 failed in
      geometry (BE006 right, CT002 left, CT014 right, CT053 left passed at 3 mm; CT028 left, CT039 right pass at
      3 mm with the new remesh; CT031 left fails at both: left out, decided 2026-12-14). With the fallback: rerun
      (only the failed lungs are redone), expected 101 / 102 on spie_aapm.
- [ ] After it: `scripts/qc_lungs.py`, the exclusions (the expiration-like lungs: rho > 300, < 1500 mL), the failed
      lungs' errors in the logs.

- [ ] Server: prepare the cohort as test lungs (`main_prepare.py --config configs/datasets/cohort_v3.json`), check the
      reports (side, phi, sign check time).
- [ ] Server: throughput of the generator on the GPU (runs/h per worker, alone and beside a training), failures by
      region of the parameter space (M2).
- [ ] `main_evaluate.py` (GNN_PLAN.md 12: surrogate vs FEM and pipeline vs reality apart, leave-one-out rules,
      learning curves on patients, per dataset, mirror ablation), `main_infer.py` (collapse % / p0 → U with the GNN
      q0 search), `main_inverse.py` (section 11).
- [ ] `physics_energy` loss (uniform q only), neural operators (GINO, Transolver, DeepONet: section 7.4),
      BiStride hierarchy per lung.
- [ ] Exp 2: fixed ramp vs ReLoBRaLo vs SoftAdapt (`exp2_data_phys.json`, `exp2_relobralo.json`); GradNorm only
      if both fail (one extra backward per term).
- [ ] AMP (bf16) for exp 1 only, if the GPU time per step matters (the physics loss stays float32).
- [ ] configs/README.md generated from the dataclasses (now written by hand).
