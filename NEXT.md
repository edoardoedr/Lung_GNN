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

- [x] IDC prepare (2026-12-14): 135 / 136 lungs (68 patients) with the lobe union closed at 5 mm, 3 mm when the
      geometry step refuses it (7 lungs; first prepare at 3 mm and the old remesh: 114 / 136). LUNGx-CT031 left
      fails at both: left out. QC (`scripts/qc_lungs.py`), decided by the user: the expiration-like CTs (rho > 300
      kg/m3 and < 1500 mL: BE002, CT021, CT023, CT027, CT029, CT042, CT046, CT050) excluded as whole patients in
      `configs/train/base.json` (16 lungs: 119 left, 60 patients); the emphysematous lungs (R01-015, R01-018, CT025
      right: LAA950 47-75 %) kept, tagged `emphysema` in the dataset configs (`tags` -> prepare_report.json); the
      small lungs of normal density kept.
- [ ] Server: write the tags into the reports (`main_prepare.py --config configs/datasets/idc_{nsclc_rg,spie_aapm}.json
      --lungs R01-015 R01-018 LUNGx-CT025`: reused lungs, ~1 min); R01-023, R01-146, CT004 (rho 270-298) to look at
      in Slicer (expiration-like below the 300 threshold?).
- [ ] eurelaps_lung's remesh retries + Netgen crash check (2026-12-14, in lung_collapse main, not released): tag it
      (0.6.3?) and move the pin in `pyproject.toml`.

- [ ] Server: prepare the cohort as test lungs (`main_prepare.py --config configs/datasets/cohort_v3.json`), check the
      reports (side, phi, sign check time).
- [ ] Server: throughput of the generator on the GPU (runs/h per worker, alone and beside a training), failures by
      region of the parameter space (M2).
- [x] 2026-12-15: `main_predict.py` (eurelaps_lung's prediction with the network: same arguments and outputs, q0
      by find_q0 with forward passes; prediction only), `scripts/export_model.py` (plain-torch model file with the
      training ranges, for 3D Slicer), `main_evaluate.py` against the FEM (`cohort_fem.json`: HD / CZ groups,
      error by distance to the hilum) or against the real collapsed lungs (`cohort_real.json`: E of loo_on003, q0
      by the network; `cohort_real_fit.json`: the fitE_on003 loads; the FEM runs' errors beside). lung_collapse:
      `predict.configure` / `finish` split from `predict.run`.
- [ ] Server: prepare the cohort (`main_prepare.py --config configs/datasets/cohort_v3.json`), its runs
      (`main_generate.py ... --cache GNN/cache_test --generation gen_cohort_v1 --target 20`: a cache folder of their
      own), `main_evaluate.py` with the three cohort configs and `val.json` (every run on its own validation
      patients, one table), `export_model.py --check-lung` (the conversion against PhysicsNeMo itself).
- [ ] 3D Slicer: the extension's option to call `eurelaps_gnn.inference.predict.run` with a model file.
- [ ] Prediction vs reality with leave-one-out rules (GNN_PLAN.md 12.2: `--params` per patient), `main_inverse.py`
      (section 11), learning curves per dataset, mirror ablation tables.
- [ ] `physics_energy` loss (uniform q only), neural operators (GINO, Transolver, DeepONet: section 7.4),
      BiStride hierarchy per lung.
- [ ] Exp 2: fixed ramp vs ReLoBRaLo vs SoftAdapt (`exp2_data_phys.json`, `exp2_relobralo.json`); GradNorm only
      if both fail (one extra backward per term).
- [ ] AMP (bf16) for exp 1 only, if the GPU time per step matters (the physics loss stays float32).
- [ ] configs/README.md generated from the dataclasses (now written by hand).
