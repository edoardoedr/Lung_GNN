# NEXT

Status and to-do of the GNN surrogate. The milestones are those of `GNN_PLAN.md` 16 (in `lung_collapse`), the
neural operators those of [NEURAL_OPERATORS_PLAN.md](NEURAL_OPERATORS_PLAN.md); the results and the decisions they
led to are in [results/RESULTS.md](results/RESULTS.md), the commands in [RUNBOOK.md](RUNBOOK.md).

## Goal (user, 2026-12-29)

The paper's experiments: the best 10 mm networks again at 3.5 mm (eurelaps_lung's fraction model), then the neural
operators (Transolver, GeoTransolver, GINO) at both meshes, the ablations, every run through the same evaluations
(validation, cohort against the FEM, cohort against the real lungs: fit and leave-one-out) into the final table and
PER_PATIENT.md.

| | MGN data | MGN + physics | MGN + admissibility | Transolver | GeoTransolver | GINO |
|---|---|---|---|---|---|---|
| **10 mm** (IDC + LUNA16, gen_v1) | exp1_luna16 ✅ | exp2_luna16 ✅ | exp1_adm_v1 (IDC only) | exp_no_transolver_fast ✅ | exp_no_geotransolver_fast (running, epoch 43, val 1.88) | exp_no_gino_fast (queued, job G) |
| **3.5 mm** (fraction, gen_fraction_v1) | exp1_fraction ✅ | exp2_fraction ✅ | exp1_admissible_fraction (epoch 9, running, lane1b) | exp_no_transolver_fraction ✅ | exp_no_geotransolver_fraction (code ✅, queued) | exp_no_gino_fraction (queued, job G) |

## Done

- Code (M0a-M4, 2026-12-11 → 12-17): config / registries / runner; prepare (eurelaps configs, public CT surfaces);
  generator (Sobol per lung, claims, rebase); dataset (cache / online / loads, split by patient, mirror,
  normaliser); losses `data_mse`, `physics_residual`, `admissibility`, ReLoBRaLo / SoftAdapt; trainer; inference
  (`main_predict.py`, `export_model.py`); evaluation (`main_evaluate.py` against fem / real / split,
  `collect_results.py`, `results_tables.py`).
- 10 mm campaign (IDC, then IDC + LUNA16, 2026-12-14 → 12-17): exp1, exp1_adm, learning curve, exp2, mirror, exp3,
  exp1_luna16 (the best MGN: val 2.27, cohort vs FEM 4.29), exp2_luna16 (the most admissible, the best against the
  real lungs, CI including 0).
- Fraction model (2026-12-16 → 12-29): static v2 / features v2 (the trees' stiffness), the mirrored residual, three
  tree variants g4 / g6 / g8; 2820 lungs, generation `gen_fraction_v1` (42300 runs, 2026-12-28); exp1_fraction (val
  3.20 mm, half the frames with inverted tets); the fraction prediction (`predict.run` takes the lung config's model;
  `cohort_real{,_fit}_fraction.json`, `cohort_fem_fraction.json`).
- Neural operators: phase A (shared infrastructure, frame sets, 2026-12-21); phase B Transolver (server contract
  test, smoke, training 2026-12-29: **1.93 mm val, 3.64 cohort vs FEM, −15 % against exp1_luna16** at half the
  parameters; against the real lungs equal to the FEM).

## Decided

- eurelaps_lung 0.6.2 pinned; the GNN covers the fast and fraction models (conforming refused: no residual);
  emphysema off for the public lungs; PhysicsNeMo 2.3.0 in the conda env `lunggnn` (A100 80GB).
- 2026-12-15 (user): no repeat of exp1 with another seed, no training "closer to the cohort", no further mirror
  ablations; physics only (exp3) not a path on its own (reopened 2026-12-31: "Physics experiments"); the mirror on in every training since LUNA16.
- 2026-12-29 (user): exp2_fraction full length despite 3.78 s / step (~55 h); exp1_admissible_fraction in parallel.
- 2026-12-31 (user): the physics is to be explored in depth, the aim a good network trained **without FEM solutions**
  ("Physics experiments" below).
- Not repeated at 3.5 mm: exp3, the learning curves on patients, the IDC-only and no-mirror runs (answered at 10 mm).

## To do (in order)

Running (RUNBOOK.md 1):

- [x] exp2_fraction (MGN + physics, 3.5 mm): finished 2026-12-31, val 3.77; 4f evaluations in the tables
      (`results_2027-01-01.csv`): worse than exp1_fraction against the FEM, far more admissible (RESULTS.md).
- [ ] exp1_admissible_fraction (MGN + admissibility, 3.5 mm): its unbounded residuals filled the container's 128 GB
      RAM (the two restarts of 2026-12-31 / 2027-01-01); resumed 2027-01-02 09:38 UTC from epoch 9 with
      `residual_cache` 256 (lane1b), then its four evaluations → `update_results.py`.
- [x] RAM check of the residuals at a training's start (`data.residual_ram_fraction`, 2027-01-02; on the server with
      the next pull).

Then:

- [ ] Read the 3.5 mm MGN row (data / physics / admissibility) and the inverted tets: which loss keeps the mesh
      admissible at 3.5 mm (exp1_fraction 57 % of the test frames, the Transolver 48 %).
- [ ] exp1_admissible_luna16 (config ✅): the 10 mm admissibility row on the same data as the others (~5 h).
- [ ] Phase C, GeoTransolver (same batching as Transolver, `ragged.per_graph`): code and tests on the Mac ✅
      (2026-12-29: `models/geotransolver.py`, stand-in in `tests/test_models.py`; the raw PhysicsNeMo 2.3.0 class
      checked on the server's CPU, with and without local features); contract test and smoke on the server, then
      10 mm and 3.5 mm trainings with their four evaluations each (job F, RUNBOOK.md). Later: local features
      (`local_features`, coordinates-only geometry), the geometry context from the surface nodes only.
- [ ] Phase D, GINO: code and tests ✅ (2026-12-31: `models/gino.py`, neuraloperator 2.0.0 in `lunggnn`; contract
      test on the server's CPU with the real libraries, GeoTransolver's too; on the GPU one 840-node lung only, 0.013 s
      forward + backward). 4.66 M parameters. Activations at 3.5 mm (computed on the CPU, not measured on the GPU):
      2.4 GB for the mean lung, 7.5 GB for the largest (58k nodes), on the 5 mm latent grid of
      exp_no_gino_fraction (user, 2026-12-31; exp_no_gino_fast: 10 mm); its step time is not measured yet. To do: smoke on the GPU, then the 10 mm and 3.5 mm
      trainings with their four evaluations each (job G, RUNBOOK.md). Later, if its accuracy asks for it: the wall
      field on the latent grid (plan, phase D.3), a finer grid / more modes, the node's own features at the output
      (today a tree thinner than the latent grid is seen only as a local mean).
- [ ] Choose the best operator on the **validation** only (error, inverted tets, time); it is "<best>" below.
- [ ] Seeds: <best> with 2 more seeds at 10 mm (~4 h each for the Transolver), if the three operators end close.
- [ ] **Longer training at 3.5 mm**: <best> from scratch, 300 epochs instead of 100 (~22 h for the Transolver). Why: at 3.5 mm
      a run sees 200k graphs (batch 4) against 800k at 10 mm (batch 16), and its training loss stays high too (Transolver
      0.142 train / 0.164 val; 10 mm 0.056 / 0.077). The flat end of the curve is also the learning rate's (1e-6), so a
      resume would not do. If it gains clearly, the MGN needs the same budget for a fair comparison (~51 h).
- [ ] **Surface weight at 3.5 mm** (`data_mse` surface_weight 2 → 5, 10), if the surface stays behind: the Transolver is
      closer to the FEM than the MGN on the nodes (cohort 5.23 / 5.80 mm) but not on the surface (ASSD 3.13 / 3.03), and the
      surface is what is compared with the real lungs (7.62 / 7.13).
- [ ] Learning curve of <best>; phase E (DeepONet): optional.
- [ ] Why the operators gain against the FEM but not against the real lungs (Transolver 3.5 mm: −10 % vs FEM,
      +0.5 mm vs real as a prediction): per patient (PER_PATIENT.md), the q0 search (collapse gap), CZ vs HD.
- [x] `export_model.py` for the Transolver (2027-01-01: `models/transolver_torch.py`, plain torch; on the Mac equal to
      PhysicsNeMo 2.3.0 with random weights). To do on the server: export the two trained runs with `--check-lung`.
- [ ] `export_model.py` for GeoTransolver and GINO, if their results are worth it (3D Slicer).
- [ ] Paper: the final table split by mesh (10 mm / 3.5 mm) and network, the per-patient tables, the ablations.
- [ ] GPU planning: two 3.5 mm trainings do not fit beside exp2_fraction (its allocator keeps ~57 GB); the next
      parallel runs start with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` from the first epoch.

## Physics experiments (user, 2026-12-31)

At 10 mm first; 3.5 mm only for what works. "Without data" = no FEM displacement in the training: the lungs' meshes and the
drawn loads stay, the FEM solutions serve the validation only (`data.source: "loads"`, as exp3).

**What we know.** exp3 (MGN, physics + admissibility): val 11.26 mm, 77 % relative error, always too little collapse. It is not
a training that failed to minimise its loss: its residual on the validation is 4 times *lower* than exp2_luna16's (0.47 mm
against 1.88) with an error 4 times *higher* (11.3 mm against 2.8). So the Jacobi-scaled residual (R / K_ii) does not
measure the distance from the solution: it weighs each node's local balance, and a smooth error over the whole lung (too little
collapse) changes it little. More epochs or another network alone are not expected to fix it: the loss first.

With data (the physics as a regulariser):

- [ ] **F1. PINO**: `exp_no_<best>_fast_phys` (config ✅, λ 0 → 0.1; ~9 h if the Transolver). Against the same operator without
      physics, and exp2_luna16. The MGN's physics: +0.29 mm against the FEM, −0.33 against the real lungs (p 0.008).
- [ ] **F2. Weight**: λ 0.01 and 0.03 on the same operator, if F1 loses against the FEM as the MGN did.

Without data, in this order (each step decides the next):

- [ ] **F3. Which loss sees the error** (no training, minutes on the CPU; code to write): on some validation frames take U between
      0, exp3's prediction and the FEM's solution, and compare how each loss below follows the true error. Go on only with a
      loss that decreases towards the FEM's solution and ranks exp3 worse than exp2_luna16.
- [ ] **F4. Preconditioned residual** (new loss, the main candidate): K0⁻¹ R instead of R / K_ii, K0 = the lung's stiffness
      matrix at rest: one step of the FEM's solver, a displacement in mm that sees the whole lung. At 10 mm (~840 nodes, 2500
      unknowns) K0's factor fits in memory per lung; at 3.5 mm (~44k) it needs an iterative solver. K0 is exact only near
      rest: at strong collapse F3 says how good it is.
- [ ] **F5. Energy** (`physics_energy`, GNN_PLAN.md 7.3): the minimum of the potential energy instead of the zero of the residual;
      only for a uniform pressure (with the gravity gradient the load has no potential): a check on a simpler problem.
- [ ] **F6. Physics only again** with the loss chosen in F3: the MGN on exp3's setting (the loss alone changes), then <best> on IDC
      + LUNA16 (the operators see the whole lung in every layer, the MGN 15 edges away). Keep the load curriculum (λ 0.2 → 1).
- [ ] **F7. Few data + physics**: FEM solutions of 10 patients, physics on all the others. Code to write: batches mixing graphs
      with and without solution (`collate` refuses them today). Against exp1_lc10 (the same 10 patients, data only: 3.50 mm):
      how many FEM runs the physics saves. The fallback if F6 is not good enough, and a result of its own.
- [ ] **F8. Physics at prediction time**: a few solver steps on the residual from the network's prediction, on the new patient's own
      mesh, without retraining. To measure: error and seconds against the FEM.

How to judge (validation, nodal error; proposed): physics only is **promising** at ≤ 3.5 mm (data of 10 patients), **good** at
≤ 2.8 (exp2_luna16), as good as the data at ≤ 2.3 (exp1_luna16). If F3 finds no loss that follows the error, or F6 stays
above ~6 mm, stop at F7. Then the usual four evaluations, the real lungs included.

## Open decisions (user)

- [ ] exp2's physics weight: keep λ 0.1, lower it (0.01-0.03: F2 above), or ReLoBRaLo.
- [ ] patient_2 (86 % collapse, volume ratio 0.137, below the training's p5 0.16): no network but exp1_luna16
      reaches it; widen the q0 box or declare it out of domain.

## Other to-dos

- [ ] `physics_residual`'s logged `residual_mm` is nan when a batch's graphs are all skipped (`losses/physics.py`:
      a nanmean over the epoch); the loss itself is right.
- [ ] Server: tags into the IDC reports (`main_prepare.py --config configs/datasets/idc_{nsclc_rg,spie_aapm}.json
      --lungs R01-015 R01-018 LUNGx-CT025`); R01-023, R01-146, CT004 (rho 270-298) to look at in Slicer.
- [ ] Cohort lungs to look at in Slicer: karl08 (the networks' largest error), karl04, karl19.
- [ ] Why some fraction lungs failed the prepare in one variant only (excluded, user 2026-12-18; the script in
      RUNBOOK.md's git history, section 2.4c before 2026-12-20).
- [ ] eurelaps_lung: tag the remesh retries + Netgen crash check (0.6.3?) and move the pin in `pyproject.toml`.
- [ ] `export_model.py --check-lung` on the server (the conversion against PhysicsNeMo itself).
- [ ] 3D Slicer: the extension's option to call `eurelaps_gnn.inference.predict.run` with a model file.
- [ ] `main_inverse.py` (GNN_PLAN.md 11): q0 and E per patient with the network.
- [ ] Later: AMP (bf16) for the data-only runs, configs/README.md generated
      from the dataclasses.
