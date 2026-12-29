# NEXT

Status and to-do of the GNN surrogate. The milestones are those of `GNN_PLAN.md` 16 (in `lung_collapse`); the
results and the decisions they led to are in [results/RESULTS.md](results/RESULTS.md).

## Done (2026-12-11 → 12-15)

- Code (M0a-M4, tests on the Mac, env `lungfem`): config / registries / runner; prepare (kinds `eurelaps_configs`
  and `surfaces`: TotalSegmentator lobes merged into the lung); generator (Sobol per lung, reused solver = fresh,
  cache with claims, rebase); dataset (sources cache / online / loads, split by patient, mirror, normaliser);
  features v1 = LoadModel bit for bit; losses `data_mse`, `physics_residual`, `admissibility`, balancers
  ReLoBRaLo / SoftAdapt; trainer (resume, checkpoints best / last); inference (`main_predict.py`, `export_model.py`
  PhysicsNeMo → plain torch); evaluation (`main_evaluate.py` against fem / real / split, `collect_results.py`);
  `split.val_from`. Two float32 bugs of `eurelaps_lung.fem.torch_physics` fixed in lung_collapse.
- Data on the server: IDC 135 / 136 lungs prepared, 119 used (60 patients; the expiration-like CTs excluded by the
  user, the emphysematous kept and tagged); generation `gen_v1` (200 runs per lung, turn "inflated" only after the
  rebase; ~1700 runs/h with no training beside it); the 16 cohort patients as test lungs (`lungs_test`, cache
  `cache_test/gen_cohort_v1`, 20 runs per lung).
- Campaign 10 mm (phase 0): exp1 (data), exp1_adm, learning curve lc10 / 20 / 40, exp2 (data + physics),
  exp1_mirror, all evaluated (v2, final checkpoints). Best: **mirror** (val 2.50 mm, cohort vs FEM 5.04) and
  **exp2** (cohort 5.07, by far the most admissible). Against the real lungs every network equals the FEM at the
  real collapse % (exp2 +0.09 mm, CI including 0); with the fitted loads 0.6-1.2 mm worse.

## Decided

- eurelaps_lung 0.6.2 pinned; fast model only (`require_fast`); mesh 10 mm; emphysema off for the public lungs;
  PhysicsNeMo 2.3.0 in the conda env `lunggnn` (A100 MIG 3g.40gb: ~8 h per training alone, ~16 h two at once).
- 2026-12-15 (user): no repeat of exp1 with another seed, no training "closer to the cohort", no further mirror
  ablations (per side); physics only (exp3) not a path on its own. The mirror goes on in the LUNA16 trainings.
- Campaign order (user): LUNA16 → 3.5 mm + vessels → neural operators. (Proposed: the operators before 3.5 mm, as
  they use the same data and the 3.5 mm architecture depends on them: 15 MGN blocks reach ~150 mm at 10 mm,
  ~50 mm at 3.5 mm. Open.)

## Now

- [ ] LUNA16 (started 2026-12-15 22:50, `GNN/luna16_chain.log`): prepare of the ~890 lungs (6 workers, ~1h40), then
      after exp3 the generation into `gen_v1`, `--target 50`. 2026-12-16 08:32: 880 lungs, 26 runs each, 3294 runs/h,
      ETA ~15:00. QC done (RESULTS.md): 33 lungs excluded in `base_luna16.json` (15 dense / small patients,
      the lung whose runs all fail, a duplicate CT). Left: the end of the generation, then phase 1.

## Phase 1: training on IDC + LUNA16 together (60 + ~440 patients)

`train/base_luna16.json`: the IDC lungs of `base.json` (same exclusions) and `luna16_*`, both from `gen_v1`, mirror on, exp1_v1's validation patients (`split.val_from`): the val
errors compare with the IDC runs on the same 1800 frames.

| Run | Config | What | Question |
|---|---|---|---|
| exp1_luna16 | `exp1_luna16.json` | data + mirror | do the geometries close the domain gap? (cohort vs FEM now 5.04 mm) |
| exp2_luna16 | `exp2_luna16.json` | data + physics + mirror | the two strengths together: accuracy of the mirror, admissibility of the physics |

- [x] The two trainings, the four evaluations, `collect_results.py` (2026-12-17, RESULTS.md): exp1_luna16 the best
      model (val 2.27 mm, cohort vs FEM 4.28, reaches patient_2); exp2_luna16 0.3-0.5 mm worse against the FEM, the
      most admissible, the best against the real lungs (−0.38 mm vs FEM, CI including 0).
- [ ] exp2's physics weight (user): keep λ 0.1, lower it (0.01-0.03), or ReLoBRaLo.
- [ ] Then, if useful: learning curve on the patients (`train_patients` 120 / 250 / all), the generation to more
      runs per lung, exp2 with ReLoBRaLo or a λ_phys sweep.
- [ ] patient_2 (86 % collapse, volume ratio 0.137, below the training's p5 0.16): widen the q0 box or declare it
      out of domain (user).

## Phase 2: 3.5 mm mesh + vessels: eurelaps_lung's fraction model (~4-6 weeks)

The trees as a per-tet stiffness factor (x100) on the standard 3.5 mm mesh: eurelaps_lung's prediction preset
with the trees (`predict.MODEL_PRESETS` "fraction", the Slicer extension's Accurate; user 2026-12-13 in
lung_collapse), reference `FEM_v4_vessels_{HD,CZ}` (`fitE_frac100`, `loo_frac100b`: 6.52 mm leave-one-out against
7.17 without the trees). The conforming model stays out (research, slower; its residual does not exist).
Commands: [RUNBOOK.md](RUNBOOK.md) phase 2.

- [x] Code (2026-12-16, tests on the Mac): `DatasetConfig.model` "fraction" (eurelaps_lung's preset + the trees
      as inputs); `require_supported` (fast, fraction; conforming refused); static.npz v2 (`tet_scale`, node / edge
      log-stiffness); features v2; the mirrored residual with the original's factors (eurelaps_lung
      `CollapseResidual(tet_scale=)`, added in lung_collapse); `mgn_physicsnemo` `checkpoint_segments`; datasets
      `idc_*_fraction`, `luna16_fraction`, `cohort_fraction`; `generate_fraction.json` (max_solve_s 600).
- [ ] Server: prepare test on one IDC patient, then the FEM throughput on its 2 lungs (`gen_fraction_test`).
      Decides: runs per lung (if ~50x slower: ~35-70 runs/h), the q0 box (the trees stiffen the lung: the same q0
      collapses less; read the volume ratio percentiles), batch_graphs / checkpoint_segments.
- [ ] The cohort as fraction test lungs (`cohort_fraction.json`, setups of FEM_v4_vessels used as they are: to
      check that each has fem/setup/problem.npz at 3.5 mm with a wall field), and its FEM test runs
      (`cache_test/gen_cohort_fraction_v1`).
- [ ] Every training lung prepared (IDC + LUNA16), the generation `gen_fraction_v1`, then the training configs
      (`train/base_fraction.json`: `lungs_fraction/*`, features v2, batch_graphs 1-2, the validation patients of
      exp1_v1 by `split.val_from`); or multi-fidelity (pretrain at 10 mm, fine-tune on few 3.5 mm runs; features
      v2 on the 10 mm lungs = zero stiffness).
- [x] Prediction and evaluation of a fraction surrogate (2026-12-29): the model of the lung's config passed to
      eurelaps_lung's configure (`tests/test_fraction.py::test_predict_fraction`); `cohort_real_fraction.json`
      (loo_frac100b), `cohort_real_fit_fraction.json` (fitE_frac100), `cohort_fem_fraction.json`
      (gen_cohort_fraction_v1). To run: RUNBOOK.md section 4.
- [ ] Graphs 20-50x larger: BiStride (raises now) or a neural operator if MGN's reach (15 blocks ~ 50 mm at
      3.5 mm) or memory is the limit.

## Phase 3: neural operators (NEURAL_OPERATORS_PLAN.md; GNN_PLAN.md 7.4, M6b)

- [x] Phase A, shared infrastructure (2026-12-21, tests on the Mac): the batch carries the geometry in mm (`pos`,
      `vol`, `origin`, `box`); one sample assembly for training and prediction (`dataset.sample_item`); `extends`
      replaces a model of another type; frame sets (`data/manifest.py`, `data.cache.freeze` / `frames_from`,
      `scripts/freeze_frames.py`, `frames` in the evaluations); `step_s` and the GPU memory peaks in metrics.csv.
      Review fixes (2026-12-22): frames.json version 2 saves the validation frames drawn (`val_frames`), a frozen
      run does not resume without its file, a `fingerprint` (generation + run times) beside the signature.
- [ ] Phase B, Transolver (`models/transolver.py`, `exp_no_transolver_fast.json`): written against PhysicsNeMo
      2.3.0's source; on the Mac its wrapper runs on a stand-in only. Left: the contract test, the timings and the
      smoke training on the server (RUNBOOK.md 3), then the training (stage 1).
- [ ] Phase C, GeoTransolver, once B's server test passes (same batching, `ragged.per_graph`).
- [ ] Phase D, GINO (neuraloperator 2.0.0, the last release; its source read 2026-12-21), before pinning it:
      without Open3D its neighbour search is a dense distance matrix (32^3 grid points x 58k nodes: ~8 GB each of
      several copies at 3.5 mm), so the pairs should come from the regular grid instead; its reduction is
      torch_scatter's `segment_csr`, a compiled kernel that a CPU-only torch_scatter (setup_server.sh's fallback)
      does not run on the GPU: check on the server. The latent box: karl04 is 331 mm high.
- [ ] Fraction: prediction and evaluation of a fraction surrogate (phase 2 above), the trained physical model in the
      model file's ranges; gradient accumulation if an operator needs a smaller batch than the baseline's.
- [ ] Phase E, DeepONet: optional.
- [ ] Experiments: the three on exp1, the best with physics (PINO), learning curve per architecture.

## Other to-dos

- [ ] Server: tags into the IDC reports (`main_prepare.py --config configs/datasets/idc_{nsclc_rg,spie_aapm}.json
      --lungs R01-015 R01-018 LUNGx-CT025`); R01-023, R01-146, CT004 (rho 270-298) to look at in Slicer.
- [ ] Cohort lungs to look at in Slicer: karl08 (the networks' largest error), karl04, karl19.
- [ ] eurelaps_lung: tag the remesh retries + Netgen crash check (0.6.3?) and move the pin in `pyproject.toml`.
- [ ] `export_model.py --check-lung` on the server (the conversion against PhysicsNeMo itself).
- [ ] 3D Slicer: the extension's option to call `eurelaps_gnn.inference.predict.run` with a model file.
- [ ] `main_inverse.py` (GNN_PLAN.md 11): q0 and E per patient with the network (the inverse use, where the GNN
      still loses 0.6-1.2 mm).
- [ ] Later: `physics_energy` loss (uniform q only), AMP (bf16) for the data-only runs, configs/README.md generated
      from the dataclasses.
