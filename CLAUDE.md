# CLAUDE.md

Guidance for Claude Code in this repository: the GNN surrogate of the `eurelaps_lung` FEM (package `eurelaps_gnn`).

| File | Content |
|---|---|
| [README.md](README.md) | principle, install, stages, experiments, how to add a model / loss |
| [configs/README.md](configs/README.md) | every config key with meaning and default |
| [NEXT.md](NEXT.md) | status, open decisions, to-do |
| [RUNBOOK.md](RUNBOOK.md) | the server commands to run next, in order, ready to copy (keep it current) |
| [results/RESULTS.md](results/RESULTS.md) | the results: trainings, evaluations, what they decided (dated); the final table at the top |
| [results/PER_PATIENT.md](results/PER_PATIENT.md) | every patient's values per run (generated from `results/csv/`) |
| `GNN_PLAN.md` in `../lung_collapse` | the plan: data, generator, features, models, losses, evaluation protocol, milestones (section numbers quoted in the code) |
| this file | how to work here, environments, architecture, implementation notes |

## Working with the user

- The user writes in Italian: answer in Italian. Code, comments, docstrings, configs and docs in English.
- **No commits unless asked.** The user commits themself.
- Results the user pastes (train_status, main_evaluate, cache_status, ...) go into `results/RESULTS.md` (dated,
  newest first, the numbers as printed; the current picture at the top kept up to date).
- **Every result CSV the user attaches** (collect_results.py `results_*.csv`, qc CSVs): copy it into `results/csv/`
  (its own name), add it to `files` of `results/runs.json` (and any new run to `runs`: data, loss, mirror), then
  `python3 scripts/results_tables.py`: it rewrites `results/PER_PATIENT.md` (every patient / lung per run, with
  mean ± SD (median) over all and over the 12 reference patients) and the **final table** of RESULTS.md (between
  `<!-- final-table -->` markers: model, data, loss, mirror, |GNN − FEM| points and ASSD on val and cohort, ASSD
  to the real lung of the GNN and of the FEM, the cohort columns on the 12 reference patients and on all 16; references
  FEM fast / fraction on the 12). Never edit those two
  by hand; then comment the new rows in RESULTS.md as before.
- **Do not install anything on the Mac** outside the conda envs (`lungfem` has torch and `eurelaps_lung` editable).
- The physics belongs to `eurelaps_lung` (the `lung_collapse` repository), not here: the features call its gravity
  functions, the physics losses its `CollapseResidual`. A physics change goes there (with its tests), and the
  user decides physics and defaults (explain the trade-off first).
- A new or changed config key goes in its dataclass (`config.py`, or the component's `Params`), in
  `configs/README.md` and, if user-visible, in `README.md`.
- Optional heavy imports (physicsnemo, torch_geometric, dgl, neuraloperator, vtk via eurelaps_lung) go inside the
  function / class that uses them.

## Environments

| Where | Use |
|---|---|
| Mac, conda env `lungfem` (`/opt/miniconda3/envs/lungfem/bin/python`) | torch 2.15 (cpu / mps), `eurelaps_lung` editable from `../lung_collapse`; **no** PhysicsNeMo, PyG, DGL. All tests run here |
| Server (`/home/jovyan`, CUDA GPU), conda env `lunggnn` (`env/setup_server.sh`, check `env/check_env.py`) | prepare, generation, training; torch 2.13 cu129, PhysicsNeMo 2.3.0 + PyG (torch_geometric, torch_scatter), eurelaps_lung[server] editable; data under `/home/jovyan/Dataset_Lungs/GNN/{lungs,lungs_test,cache,runs}` |

## Commands

```bash
/opt/miniconda3/envs/lungfem/bin/python tests/test_config.py     # each test file runs alone (or pytest tests/)
/opt/miniconda3/envs/lungfem/bin/python tests/test_cache.py
/opt/miniconda3/envs/lungfem/bin/python tests/test_features.py   # vs LoadModel, mirror (real lung)
/opt/miniconda3/envs/lungfem/bin/python tests/test_prepare.py    # kind surfaces: lobe union, karl04 left as a public lung (~1.5 min)
/opt/miniconda3/envs/lungfem/bin/python tests/test_generate.py   # FEM runs, worker processes (~2 min)
/opt/miniconda3/envs/lungfem/bin/python tests/test_losses.py
/opt/miniconda3/envs/lungfem/bin/python tests/test_models.py
/opt/miniconda3/envs/lungfem/bin/python tests/test_train.py      # the three data sources end to end
/opt/miniconda3/envs/lungfem/bin/python tests/test_fraction.py   # the fraction model: karl04 with its trees, static v2, mirror residual
python main_prepare.py --config configs/datasets/<d>.json [more] [--workers N] [--lungs ID ...] [--verbose]   # a line per lung
python scripts/prepare_status.py LUNGS_DIR [--watch S] [--all] [--dataset NAME]                # a prepare's progress, from another terminal
python scripts/qc_lungs.py --lungs 'GLOB' [--setups DIR] [--csv FILE]       # quality flags of prepared lungs
python scripts/tree_volume.py SETUP_DIR --trees NAME:AIRWAYS,ARTERIES,VEINS [--trees ...] [--csv F] [--skip-missing]   # tree volume in a lung's mesh (fraction model), tree sets compared; --summary F
python main_generate.py --config configs/generate.json --lungs 'GLOB' --cache DIR --generation NAME [--workers N] [--solver-cache N]
python main_generate.py --config configs/generate.json --show LUNG_FOLDER SEED
python scripts/cache_status.py CACHE/GENERATION [--watch S] [--lungs GLOB] [--target N]                   # a generation's runs, throughput, failures
python scripts/rebase_generation.py CACHE/GENERATION --config configs/generate.json [--apply]   # new sampling: keep the runs drawn identically
python main_train.py --config configs/train/<exp>.json [--set k=v ...] [--resume]
python scripts/run_queue.py QUEUE_FILE                                      # trainings in sequence (configs/queues/*.txt; outcomes in QUEUE.done)
python scripts/train_status.py RUNS_DIR [--watch S]                          # every training: state, epochs, ETA, val errors
python scripts/eval_frames.py RUN_DIR [--checkpoint best|last|PATH] [--split val|train] [--top K]   # per-frame errors of a run
python main_evaluate.py --config configs/evaluate/cohort_{fem,real,real_fit}.json [--set k=v ...]   # runs vs FEM / vs the real lungs
python main_evaluate.py --config configs/evaluate/val.json [--set split=train max_frames=5000]       # every run on its own split
python scripts/collect_results.py --eval EVAL_DIR --runs RUNS_DIR --names N [N ...] --out FILE.csv   # every result in one CSV (for RESULTS.md)
python3 scripts/results_tables.py                                   # results/csv/* -> PER_PATIENT.md + the final table of RESULTS.md (Mac, plain Python)
python scripts/export_model.py RUN_DIR [--check-lung LUNG_DIR]               # model file: plain torch + training ranges
python main_predict.py --gnn MODEL --config PATIENT.json --collapse 40|target | --p0 300 [--frames N]   # prediction only
/opt/miniconda3/envs/lungfem/bin/python tests/test_inference.py   # conversion, static in memory, predict end to end, evaluate
```

Real-lung test fixtures (`tests/helpers.py`): karl04 of `../lung_collapse/results/FEM_v3/karl04` prepared as
`test_a` and `test_b` (same geometry, two patients, two datasets) into `tests/.tmp/lungs`, and a cache
`tests/.tmp/cache/gen_test` with 4 runs of 3 frames per lung, built on first use (~2 min) and reused. The
fixtures' FEM is cpu + float64 + SciPy (identical everywhere); on the server `GNN_TEST_DEVICE=cuda` (fixtures in
`tests/.tmp_cuda`), with `GNN_TEST_CASE` / `GNN_TEST_DATA` pointing at karl04's v3 folder and surfaces. Delete
`tests/.tmp` after a change of `prepare/static.py`, the generator or `eurelaps_lung`'s FEM.

## Architecture

Stages in packages, a `main_*.py` per stage (parse → `config.load` → `runner.start` → `stage.run`):

| Package | Job |
|---|---|
| `config.py` | JSON → dataclasses: `extends`, `--set` with list indices, unknown keys = errors, `_` comments; stage configs `DatasetConfig`, `GenerateConfig` (+ `SamplingConfig`), `TrainConfig` (+ `DataConfig` ...) |
| `registry.py` | `MODELS`, `LOSSES`, `BALANCERS`, `METRICS`: `{"type": name | "module:Class", "params": {...}}` checked against the class's `Params` |
| `types.py` | `LungStatic`, `Load`, `Sample`, `GraphInfo`, `Batch`: what the packages exchange |
| `versions.py`, `runner.py` | versions (eurelaps_lung + git + rules hash, torch, physicsnemo); run folder, logs, config_used |
| `prepare/` | eurelaps_lung config → `lungs/<id>/{lung.json, static.npz, prepare_report.json}` (`static.py`: edges, node types, normals, wall gap / direction, hilum distance, side); `surfaces.py`: kind `surfaces` (public CTs: lobes merged into the lung, a config per side from the new-patient template) |
| `generate/` | `sampling.py` (Sobol per lung → `Draw` → `--set` overrides), `worker.py` (`LungSolver` reused per lung, `next_task`, `worker_loop`, a subprocess), `pool.py` (`GeneratorPool`: processes, stop file) |
| `data/` | `cache.py` (one file per run, claims, jsonl index), `static.py` (`StaticStore`: lungs, mirror, `CollapseResidual` per lung), `features.py` (`FeatureSpec`, versioned), `samplers.py` (descriptors, not indices), `dataset.py` (`GraphDataset`, `collate`), `normalise.py`, `splits.py` (by patient), `__init__.build_data` |
| `models/` | `base.SurrogateModel` (normalisation, hard clamp, spec check, describe / load), `mgn_torch.py`, `mgn.py` (PhysicsNeMo, lazy) |
| `losses/` | `data_mse`, `physics_residual`, `admissibility`; `CompositeLoss` (weights with schedules, optional balancer); `balance.py` (`BALANCERS`: `relobralo`, `softadapt`) |
| `metrics/` | `nodal_error`, `collapse_percent_error`, `admissibility`, `physics_residual` (per graph) |
| `training/` | `trainer.run` (only through the registries), `checkpoint.py`, `optim.py` (`adam` / `adamw` / `"module:Class"`) |
| `inference/` | `surrogate.Surrogate` (run folder / checkpoint / model file; `static_of`: the static graph in memory; `check`: training ranges), `predict.run` (eurelaps_lung's prediction with the network), `export.py` (model file, PhysicsNeMo → mgn_torch) |
| `evaluation/` | `frames.py` (per-frame rows, hilum-distance bins, tables: eval_frames and main_evaluate), `run.py` (main_evaluate, against fem), `real.py` (against the real collapsed lungs), `split.py` (against split: each run's own val / train frames) |

## Implementation notes

- **Prepare, kind surfaces**: eurelaps_lung's `run_steps` calls `sys.exit(1)` on a failed step (its CLI); `prepare_lung`
  runs the steps one at a time (`run_steps_one_by_one`) and turns that `SystemExit` into `StepFailed` (the step,
  and the step's exception from `SystemExit.__context__` in one line), so a dataset goes on. `Progress` writes a
  line per lung to the logger `eurelaps_gnn.progress` (all a brief console shows: `runner.setup_logging(brief=True)`,
  Python warnings to the log file) and `_prepare/<dataset>/progress.{json,tsv}` (`scripts/prepare_status.py`). `run_lungs` runs the per-lung tasks
  (`surfaces.surface_lung`, `config_lung`: module-level, pickled) in the main process or, `--workers N`, in a
  spawned process pool (CUDA per process for the sign check; BLAS / ITK / torch threads = available CPUs / N); each lung logs
  to `logs/lungs/<lung_id>.log`; results come back as tuples (no exception crosses a process). The lobe union (`merge.json`) is closed at
  `merge_closing_mm` 5 mm, and at `merge_closing_retry_mm` 3 mm when the geometry step refuses it (2026-12-14, IDC:
  at 3 mm 10 of 136 lungs kept a narrow gap ACVD / Netgen cannot mesh at any cluster count, at 5 mm 6 others
  failed; the two differ on < 1 % of the surface, volume +0.1-0.3 %; `surfaces.surface_lung` catches the
  geometry step's `StepFailed` only); a setup merged with other settings is merged, set up and prepared again (its
  `problem.npz` and `lungs/<id>/` removed first).
  A surface ACVD leaves non-manifold only at some cluster counts (spie_aapm BE002 left) and a trial Netgen that
  crashes (LUNGx-CT028 left) are eurelaps_lung's business (its remesh retries, after 0.6.2), not this package's.

- **The cache** (`data/cache.py`): a run is `runs/<lung>/<seed>.npz`, written to a tmp file and renamed; its index
  line goes to the writer's own `index/<worker>.jsonl` (appends never interleave); `claims/<lung>/<seed>` created
  with `O_EXCL`; stale claims (older than 2 × max_solve_s × frames + 5 min) are taken over. A run file without its index line (writer killed between the two) is removed by the claim
  that finds it, after a refresh with the claim in hand (2026-12-14: one such orphan stalled every worker on that
  lung). The workers run in their own session (Ctrl-C reaches the generator, which stops them by the stop file) and
  stop when their parent is gone. A generation is
  defined by `generation.json` (the GenerateConfig without comments + eurelaps_lung version + rules hash): other
  settings or another FEM version raise `GenerationMismatch`; a lung whose `lung.json` / `problem.npz` hash changed
  too. `refresh()` reads only complete new lines. The index line carries per-frame `J_min`, volume ratio and wall
  penetration, so the sampler filters frames without opening files.
- **CPU threads**: `runner.available_cpus()` = `os.cpu_count()` bounded by the affinity and the cgroup quota. The
  server's container shows 128 cores and allows 16 (2026-12-14): threads sized on 128 (4 generator workers x 32,
  a training at torch's default) stalled a training's normaliser fit at 1600 % CPU. Prepare workers, generator
  workers (`threads`) and the training process (`threads`, null = CPUs / 4) are sized on it.
- **Rebasing a generation** (`scripts/rebase_generation.py`): a run's draw is a function of its own Sobol point,
  one coordinate per parameter, so a new law for one parameter changes only the runs whose value changes; the
  script keeps a run whose eurelaps_lung overrides are the same strings under the new `sampling` (nothing else
  may change), moves the others to `_dropped/`, rewrites the index and `generation.json` (old settings under
  `rebased`); the generator then solves the missing seeds first. Used 2026-12-14 on gen_v1: turn "collapsing"
  (20 %) dropped, the data are turn "inflated" only (the user's model).
- **Samplers yield descriptors** (`("run", path, frame, mirrored)` / `("load", lung, seed, lam, mirrored)`), so the
  DataLoader workers (persistent) never hold a stale list; each worker has its own `StaticStore` and an LRU of open
  runs. The mirror is decided in the sampler (deterministic per epoch).
- **Batch.graphs** holds `GraphInfo` (key, load, q per triangle, body force), not the static arrays: losses and
  metrics take the lung from the main process's `StaticStore` (`store[key]`, `store.residual(key, device, dtype,
  barrier_floor)`, `store.jacobi(key, nu, ...)`, cached).
- **Generator**: one `LungSolver` per (worker, lung) (an LRU of `solver_cache`); per run `solver.reset()`,
  `set_body` when the run has a body force, `set_regions`, then the ramp lam = k / frames warm-started. A reused
  solver gives the fresh solver's U exactly (`test_reuse_equals_fresh`). A dropped solver's GPU memory is freed (`gc.collect()` + `empty_cache`): 12 workers x 4 kept solvers
  over thousands of lungs filled an A100 80GB (2026-12-18); `--solver-cache 1` when the runs go breadth-first. Both pools run under
  CUDA MPS hung after ~1 h (the second at 35 GB): no MPS for the generator. The worker's extra overrides are
  `solver.device` (pool config) and `solver.max_solve_s` (generation); `lung_overrides` of the generation must not
  hold machine settings (they define the generation).
- **Sampling** (`generate/sampling.py`): the run seed indexes a scrambled Sobol point of the lung (scramble =
  crc32(generation seed / lung id)); E and q0 log-uniform in fixed boxes; position classes by weights;
  "lateral_up" = the side that puts this lung up (left lung up = gravity −x). `predict_command` gives the
  `main_predict.py` command of a run (lung_collapse).
- **Fast and fraction models** (2026-12-16): since eurelaps_lung 0.5.0 a config may give the airway / vessel trees
  a material of their own: as a per-tet stiffness factor on the standard mesh (`fraction`, eurelaps_lung's
  prediction preset with the trees, the Slicer extension's Accurate) or as tets of their own on a refined mesh
  (`conforming`). `data/static.require_supported` takes fast and fraction and refuses conforming (prepare,
  generator worker, StaticStore, inference; `CollapseResidual` has no `structure_materials`). A fraction lung:
  `DatasetConfig.model` "fraction" puts the trees as `inputs.<tree>` and eurelaps_lung's preset
  (`predict.structure_overrides`: x100, 3.5 mm) before the dataset's overrides; `tet_scale_of` = eurelaps_lung's
  `fraction_scale` on the solver option the FEM uses, stored in static.npz (version 2: `tet_scale`,
  `node_log_stiffness` = log of the volume-weighted mean around a node, `edge_log_stiffness` = log of the mean of
  the tets holding the edge; a version-1 file loads as ones / zeros); features v2 add them. The mirror: the
  factors are per tet, unchanged by the reflection, but eurelaps_lung would rasterise the trees' surfaces onto
  the mirrored mesh (wrong tets), so `StaticStore.residual` gives `CollapseResidual` the original's factors
  (`tet_scale`, added to eurelaps_lung 2026-12-16; `tests/test_fraction.py`: mirrored = original to 1e-15). The
  fast and fraction setups share `fem/setup/` in eurelaps_lung: a fraction dataset has its own `setups_dir` and
  `output_dir` (`*_fraction.json`), never the 10 mm ones. The public fraction lungs come in three tree variants (2026-12-17, user): VeScan's trees cut at 4, 6, 8 generations (`*_fraction_g4.json`, `*_fraction.json` = g6, `*_fraction_g8.json`; `surfaces.structures` absolute with `{patient}`), spanning the cohort fits' tree volume (1.6-6.4 % of the lung); `DatasetConfig.variant` goes into the lung ids, not into patient_id (same split). The cohort's fraction lungs take the fits' trees (`trees_inflated_fitE_v4`), not the configs' `inputs.structures`. Prediction with a fraction surrogate
  (`inference/predict.py`: `model` still refused) and the evaluation against `fitE_frac100` / `loo_frac100b`:
  to do (NEXT.md phase 2).
- **Residuals in RAM** (2026-12-16): a `CollapseResidual` is ~32 MB (the wall grid, 7.8 M floats); IDC + LUNA16
  mirrored is ~1900 of them (60 GB). The training's `StaticStore(folders, device_residuals=data.residual_device_cache)`
  builds each once on the CPU and copies it to the GPU on use (`to_device`: a copy of the eurelaps_lung objects
  with their tensors moved), the last N kept there (LRU); `jacobi` takes the caller's `barrier_floor` so it reuses
  that residual. The evaluations keep `None` (built on the device). Test: `test_losses.test_residual_device_cache`
  (mps or cuda).
- **Physics loss and inverted tets**: a graph with a tet at J ≤ 1e-6 has no residual (`J^-2/3`); it is skipped
  and counted (`skipped_graphs`), the `admissibility` term (det F only, always finite) brings it back.
- **float32**: the residual of a FEM state in float32 is 1.3e-6 mm (Jacobi-scaled), float64 9.7e-7 mm. Two float32
  bugs of `eurelaps_lung.fem.torch_physics` were found here and fixed there (2026-12-11): the wall field read
  TorchFEM's centred coordinates against its absolute origin, and its stencil could leave the grid.
- **Normaliser**: inputs mean / SD per channel, output scale only (mean 0) so the clamp acts on mm; fitted on
  `data.normaliser_frames` frames at the start, frozen, in the model's state (buffers `norm.*`).
- **Splits**: by patient (`prepare_report.json` `patient_id`), stratified by `split.stratify` with the rounding
  carried across strata; `hold_out_dataset` = leave-one-dataset-out. Written to `split.json`.
- **What comes from PhysicsNeMo and what not**: the models (`mgn_physicsnemo`); any of its optimisers through
  `optim.type: "module:Class"`. Not its losses: the data term is a few lines, the physics is the FEM's residual
  (PhysicsNeMo-Sym's PDEs would be another physics). The balancers ReLoBRaLo and SoftAdapt are rewritten from
  PhysicsNeMo-Sym (same rules and defaults, numpy, testable on the Mac). GradNorm (needs per-term gradients of
  the shared weights, one extra backward per term) is not written.
- **Loss balancer**: one call of `CompositeLoss` = one balancer step, so call it once per training batch; the
  validation `CompositeLoss` is built with `balance=False`. It sees the raw L_i (not w_i L_i: a weight schedule
  is not a change of the loss); a step with a term ≤ 0 or non-finite (physics_residual with all graphs
  skipped) is not recorded and reuses the last multipliers; a term switched on later starts at λ = 1.
- **The training loop vs the PhysicsNeMo MeshGraphNet examples** (vortex_shedding_mgn, deforming_plate, read
  2026-12-11): same Adam + exponential decay (theirs per step, ours per epoch of fixed steps); ours adds what they
  lack: seeding, validation in `eval()` / `no_grad`, gradient clipping and its logged norm, stop on a
  non-finite loss or gradient, atomic checkpoints with the scheduler, the balancer and the random states, resume
  at epoch + 1 (vortex_shedding_mgn re-runs the saved epoch). Not taken (yet): AMP / GradScaler (the physics
  loss wants float32; possible for exp1 only), DDP (one GPU), `pin_memory` (Batch has no `pin_memory()`),
  `torch.compile`.
- **Prediction** (`inference/predict.py`, `main_predict.py`): `eurelaps_lung.predict.configure` (split from its `run`,
  2026-12-15: the physics of a prediction without the collapse step) gives the config; the network replaces only
  the solve: `find_q0` (eurelaps_lung) with a forward pass as `solve`, `write_run` / `make_sequence` with
  `SurrogateCore` (the FEM core's interface; `solve(lam q_run)` = the network at lam). The features' load is
  checked against `LoadModel.forward_level` on every prediction. `fem_setup.mesh_size_mm` is forced to the training
  lungs' size (the model's ranges): eurelaps_lung rebuilds a setup of another size, and the cohort configs ask 3.5
  mm while their campaign-v3 setups (and the training) are 10 mm. 2026-12-15: a test linked karl04's `fem/` into a
  temporary output_dir and that rebuild overwrote `results/FEM_v3/karl04/fem/setup` (restored: fem_setup with the
  v3 settings, identical to static.npz of the fixtures). Never link a setup into a run folder: copy it. The
  evaluation predicts with `rebuild=False` (`setup_change`: an error instead of a new setup in someone's data).
  `main_predict` only predicts (user, 2026-12-15): the comparisons, with the FEM or with the real lungs, are
  `main_evaluate`'s.
- **PhysicsNeMo → plain torch** (`inference/export.py`): MeshGraphNet 2.3.0 has the layout of mgn_torch (MLP
  `model.{0,2,4}` Linear + `5` LayerNorm, decoder without norm, `processor_layers` = edge, node, edge, ...); its node
  MLP takes [aggregated, node] (mgn_torch [node, aggregated]): the first weight's column halves are swapped.
  Tested against PhysicsNeMo's forward written out in `tests/test_inference.py` (4e-7); `--check-lung` compares
  with the real PhysicsNeMo model on the server.
- **mgn_physicsnemo** is written against PhysicsNeMo 2.3.0 (source read 2026-12-12): same constructor arguments;
  `forward` takes a PyG `Data` only (DGL gone) and needs torch_scatter; messages go `edge_index[0] → [1]`, as in
  mgn_torch. Runs on the server (2026-12-14: `env/check_env.py` 0.48 s / step and 16.4 GB for 16 graphs x 1200
  nodes on the A100 MIG 3g.40gb; the contract test passes); not on the Mac (no PhysicsNeMo). `bistride_mgn_physicsnemo` raises (hierarchy not built).
