# CLAUDE.md

Guidance for Claude Code in this repository: the GNN surrogate of the `eurelaps_lung` FEM (package `eurelaps_gnn`).

| File | Content |
|---|---|
| [README.md](README.md) | principle, install, stages, experiments, how to add a model / loss |
| [configs/README.md](configs/README.md) | every config key with meaning and default |
| [NEXT.md](NEXT.md) | status, open decisions, to-do |
| [NEURAL_OPERATORS_PLAN.md](NEURAL_OPERATORS_PLAN.md) | the plan of the neural operators (phases A-E, stages 0-4); what is done: NEXT.md phase 3 |
| [RUNBOOK.md](RUNBOOK.md) | the server commands to run next, in order, ready to copy (keep it current) |
| [results/RESULTS.md](results/RESULTS.md) | the results: trainings, evaluations, what they decided (dated); the final table at the top |
| [results/PER_PATIENT.md](results/PER_PATIENT.md) | every patient's values per run (generated from `results/csv/`) |
| [results/STATISTICS.md](results/STATISTICS.md) | paired statistics per patient, mesh quality, cost, missing evaluations (generated) |
| `GNN_PLAN.md` in `../lung_collapse` | the plan: data, generator, features, models, losses, evaluation protocol, milestones (section numbers quoted in the code) |
| this file | how to work here, environments, architecture, implementation notes |

## Working with the user

- The user writes in Italian: answer in Italian. Code, comments, docstrings, configs and docs in English.
- **No commits unless asked.** The user commits themself.
- Results the user pastes (train_status, main_evaluate, cache_status, ...) go into `results/RESULTS.md` (dated,
  newest first, the numbers as printed; the current picture at the top kept up to date).
- **New results**: `python3 scripts/update_results.py` on the Mac (`--dry-run`: only what is new) collects every new
  evaluation from the server through `hub`, saves it in `results/csv/results_<date>.csv`, updates `results/runs.json` and
  rewrites the **final table** of RESULTS.md (between `<!-- final-table -->` markers), `results/PER_PATIENT.md` and
  `results/STATISTICS.md`: never edit those by hand. Then check the labels of the runs it added and comment the new rows in
  RESULTS.md. The final table's columns are the user's: do not change them. The questions of STATISTICS.md are the
  `comparisons` of runs.json. A CSV the user attaches: into `results/csv/` (its own name) and `files`, then
  `python3 scripts/results_tables.py`. QC CSVs (`qc_*.csv`) stay out of runs.json.
- **Do not install anything on the Mac** outside the conda envs (`lungfem` has torch and `eurelaps_lung` editable).
- The physics belongs to `eurelaps_lung` (the `lung_collapse` repository), not here: the features call its gravity
  functions, the physics losses its `CollapseResidual`. A physics change goes there (with its tests), and the
  user decides physics and defaults (explain the trade-off first).
- A new or changed config key goes in its dataclass (`config.py`, or the component's `Params`), in
  `configs/README.md` and, if user-visible, in `README.md`.
- Optional heavy imports (physicsnemo, torch_geometric, dgl, neuraloperator, vtk via eurelaps_lung) go inside the
  function / class that uses them.

## Running on the server (`hub`)

`hub` (guide: `~/Desktop/Code personal project/hub-kit/GUIDA.md`) runs commands on the JupyterHub server from the Mac,
through its terminals API; repo there `~/Lung_project/Lung_GNN`, data `$G` = `/home/jovyan/Dataset_Lungs/GNN`.

- Short command: `hub 'cd ~/Lung_project/Lung_GNN && ...'` (timeout 120 s, `-t SEC`). Every call is a new shell:
  `cd` each time and run Python with `conda run -n lunggnn python ...` (or `conda activate lunggnn` first).
- Long job: `hub -b NAME '...'`, status / log `hub -s NAME`, all jobs `hub -s`, stop `hub -k NAME`. Descriptive
  names, never reused (the same name overwrites the log). Jobs die if the server restarts (as `nohup` ones).
- Files: `hub -g REMOTE [LOCAL]` downloads, `hub -p LOCAL [REMOTE]` uploads (inside the home, not hidden). Only the
  files the user asks for; never patient data.
- Read-only checks (status, logs, `cache_status`, `train_status`, `nvidia-smi`, `pgrep`) need no confirmation.
  **Ask first** before: a GPU job, stopping a job (`hub -k`, kill), `rm`, overwriting files or results (`-f`), a
  `git pull` while a job runs. Check `nvidia-smi` before proposing a GPU job.
- Queues of several steps: a script in `~/queues/` (outside the repository, uploaded with `hub -p`), sourcing
  `~/queues/common.sh` (conda, `$G`, the helpers `ev CONFIG NAME [RUNS]`, `stepval`, `le`), started with
  `hub -b NAME 'bash ~/queues/<script>.sh'`; jobs that must wait for another use a marker file there. In such a
  script `set -o pipefail`, never `set -u` (conda's activate / deactivate scripts fail on it: 2026-12-27).
- With the VPN on, the Mac reaches the server but not github.com: the user pushes with the VPN off; without it
  `hub` answers "non raggiungibile".
- Never edit code on the server: edit here, the user commits and pushes, then `git pull --ff-only` there. Note the
  job name and the server's commit (`git rev-parse --short HEAD`) of every training.
- Never print patient data, never read the token.

## Environments

| Where | Use |
|---|---|
| Mac, conda env `lungfem` (`/opt/miniconda3/envs/lungfem/bin/python`) | torch 2.15 (cpu / mps), `eurelaps_lung` editable from `../lung_collapse`; **no** PhysicsNeMo, PyG, DGL. All tests run here |
| Server (`/home/jovyan`, CUDA GPU), conda env `lunggnn` (`env/setup_server.sh`, check `env/check_env.py`) | prepare, generation, training; torch 2.13 cu129, PhysicsNeMo 2.3.0 + PyG (torch_geometric, torch_scatter), eurelaps_lung[server] editable; data under `/home/jovyan/Dataset_Lungs/GNN/{lungs,lungs_fraction,lungs_test,lungs_test_fraction,fem_setups,fem_setups_fraction,cache,runs}` |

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
python main_evaluate.py --config configs/evaluate/cohort_{fem,real,real_fit}_fraction.json [--set ...]   # the same for the fraction runs (3.5 mm)
python main_evaluate.py --config configs/evaluate/val.json [--set split=train max_frames=5000]       # every run on its own split
python scripts/freeze_frames.py RUN_DIR --out FILE.json                      # the frame set of a training that did not freeze it (data.cache.frames_from)
python scripts/collect_results.py --eval EVAL_DIR --runs RUNS_DIR --names N [N ...] --out FILE.csv   # every result in one CSV (for RESULTS.md)
python3 scripts/results_tables.py                                   # results/csv/* -> PER_PATIENT.md, STATISTICS.md + the final table of RESULTS.md (Mac, plain Python)
python3 scripts/update_results.py [--dry-run]                       # the new evaluations from the server (hub), then results_tables.py
/opt/miniconda3/envs/lungfem/bin/python tests/test_results.py    # the results scripts (statistics vs scipy, collection, tables)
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
| `config.py` | JSON → dataclasses: `extends`, `--set` with list indices as dotted numbers (`loss.terms.1.weight=0.1`; `terms[1]` is no index: inside a free dict as `loss` it becomes a key `terms[1]`, silently), unknown keys = errors, `_` comments; stage configs `DatasetConfig`, `GenerateConfig` (+ `SamplingConfig`), `TrainConfig` (+ `DataConfig` ...) |
| `registry.py` | `MODELS`, `LOSSES`, `BALANCERS`, `METRICS`: `{"type": name | "module:Class", "params": {...}}` checked against the class's `Params` |
| `types.py` | `LungStatic`, `Load`, `Sample`, `GraphInfo`, `Batch`: what the packages exchange |
| `versions.py`, `runner.py` | versions (eurelaps_lung + git + rules hash, torch, physicsnemo); run folder, logs, config_used |
| `prepare/` | eurelaps_lung config → `lungs/<id>/{lung.json, static.npz, prepare_report.json}` (`static.py`: edges, node types, normals, wall gap / direction, hilum distance, side); `surfaces.py`: kind `surfaces` (public CTs: lobes merged into the lung, a config per side from the new-patient template) |
| `generate/` | `sampling.py` (Sobol per lung → `Draw` → `--set` overrides), `worker.py` (`LungSolver` reused per lung, `next_task`, `worker_loop`, a subprocess), `pool.py` (`GeneratorPool`: processes, stop file) |
| `data/` | `cache.py` (one file per run, claims, jsonl index), `static.py` (`StaticStore`: lungs, mirror, `CollapseResidual` per lung), `features.py` (`FeatureSpec`, versioned), `samplers.py` (descriptors, not indices), `manifest.py` (frame sets, `frames.json`), `dataset.py` (`sample_item`, `GraphDataset`, `collate`), `normalise.py`, `splits.py` (by patient), `__init__.build_data` |
| `models/` | `base.SurrogateModel` (normalisation, hard clamp, spec check, describe / load), `mgn_torch.py`, `transolver_torch.py` (plain torch), `mgn.py`, `transolver.py` and `geotransolver.py` (PhysicsNeMo, lazy), `gino.py` (neuraloperator, lazy), `ragged.py` (dense models on graphs of different sizes) |
| `losses/` | `data_mse`, `physics_residual`, `admissibility`; `CompositeLoss` (weights with schedules, optional balancer); `balance.py` (`BALANCERS`: `relobralo`, `softadapt`) |
| `metrics/` | `nodal_error`, `collapse_percent_error`, `admissibility`, `physics_residual` (per graph) |
| `training/` | `trainer.run` (only through the registries), `checkpoint.py`, `optim.py` (`adam` / `adamw` / `"module:Class"`) |
| `inference/` | `surrogate.Surrogate` (run folder / checkpoint / model file; `static_of`: the static graph in memory; `check`: training ranges), `predict.run` (eurelaps_lung's prediction with the network), `export.py` (model file, PhysicsNeMo → mgn_torch) |
| `evaluation/` | `frames.py` (per-frame rows, hilum-distance bins, tables: eval_frames and main_evaluate), `run.py` (main_evaluate, against fem), `real.py` (against the real collapsed lungs), `split.py` (against split: each run's own val / train frames) |

## Implementation notes

- **Prepare, kind surfaces**: eurelaps_lung's `run_steps` calls `sys.exit(1)` on a failed step; `prepare_lung` runs
  the steps one by one and turns that `SystemExit` into `StepFailed` (step + the exception from `__context__`), so a
  dataset goes on. `Progress`: a line per lung on the logger `eurelaps_gnn.progress` (the brief console) and
  `_prepare/<dataset>/progress.{json,tsv}` (`scripts/prepare_status.py`). `--workers N`: a spawned process pool of
  module-level tasks (`surfaces.surface_lung`, `config_lung`), threads = available CPUs / N, a log per lung in
  `logs/lungs/`, results as tuples. The lobe union (`merge.json`) is closed at `merge_closing_mm` 5 mm, at
  `merge_closing_retry_mm` 3 mm when the geometry step refuses it (IDC 2026-12-14: each value alone lost 6-10 of
  136 lungs; < 1 % of the surface apart). A setup merged with other settings is redone from scratch. Remeshing
  failures (ACVD non-manifold, Netgen crashes) are eurelaps_lung's business, not this package's.
- **The cache** (`data/cache.py`): a run is `runs/<lung>/<seed:06d>.npz` (tmp + rename), its index line in the
  writer's own `index/<worker>.jsonl`; claims `claims/<lung>/<seed>` with `O_EXCL`, taken over when older than
  2 x max_solve_s x frames + 5 min. A run file without its index line (writer killed between the two) is removed by
  the claim that finds it. A generation = `generation.json` (GenerateConfig + eurelaps_lung version + rules hash):
  other settings (the key order of `sampling.collapse` / `turn` included: it decides the draws), another FEM version
  or rules raise `GenerationMismatch`; another eurelaps_lung git commit only warns. The lungs' `lung.json` /
  `problem.npz` are hashed as they are now (size + mtime in `lungs.json` skip unchanged files): changed after
  prepare (static.npz stale) or since the lung entered the generation = `GenerationMismatch`. The index
  line carries per-frame `J_min`, volume ratio and wall penetration (the sampler filters without opening files).
- **Generator**: workers in their own session (Ctrl-C reaches the generator, which stops them by the stop file),
  stopping when their parent is gone. `next_task`: the validation lungs' seeds 0..val_runs-1 first (`--val`), then
  the lung with the fewest runs, its lowest free seed (breadth-first). A claim counts only while its owner lives (same host:
  pid alive, not a zombie; another host: younger than the stale time): a dead worker's seed is given again and taken
  over; a worker with nothing free waits while others still hold live claims. `generate.run` raises `Incomplete`
  (main_generate exit 1, 130 on Ctrl-C) when a worker exited with an error or lungs are below the target. One `LungSolver` per (worker, lung), an LRU of
  `solver_cache`; per run `reset()`, `set_body`, `set_regions`, the ramp lam = k / frames warm-started; a reused
  solver gives the fresh one's U exactly (`test_reuse_equals_fresh`). A dropped solver's GPU memory is freed
  (`gc.collect()` + `empty_cache`); breadth-first over thousands of lungs: `--solver-cache 1` (12 workers x 4
  solvers filled an A100 80GB, 2026-12-18). **No CUDA MPS**: both MPS pools hung within ~1 h (workers spinning in a
  CUDA call), without MPS 49 h clean; 12 workers share the GPU (~3x one worker, the GPU is the limit). The worker's
  extra overrides are `solver.device` and `solver.max_solve_s`; `lung_overrides` of a generation hold no machine
  settings (they define it).
- **CPU threads**: `runner.available_cpus()` = `os.cpu_count()` bounded by affinity and cgroup quota (the server's
  container shows 128 cores, allows 16). Prepare workers, generator workers (`threads`) and the training (`threads`,
  null = CPUs / 4) are sized on it.
- **Sampling** (`generate/sampling.py`): the seed indexes a scrambled Sobol point of the lung (scramble =
  crc32(generation seed / lung id)), one coordinate per parameter; E and q0 log-uniform; position classes by
  weights; "lateral_up" = the side that puts this lung up (left lung up = gravity −x). `predict_command`: a run's
  `main_predict.py` command (lung_collapse). **Rebasing** (`scripts/rebase_generation.py`): a new law for one
  parameter changes only the runs whose value changes; the script keeps the runs with the same override strings,
  moves the others to `_dropped/`, rewrites index and `generation.json` (gen_v1 2026-12-14: turn "inflated" only).
- **Samplers yield descriptors** (`("run", path, frame, mirrored)` / `("load", lung, seed, lam, mirrored)`): the
  persistent DataLoader workers never hold a stale list; each has its own `StaticStore` and an LRU of open runs; the
  mirror is decided in the sampler (deterministic per epoch). The training refreshes the cache at each epoch
  (`set_epoch`); the validation frames are fixed at its start (`validation_items`: seeds 0..val_runs-1).
- **Frame sets** (`data/manifest.py`, 2026-12-21): every training writes `<run>/frames.json`: its validation runs and,
  with `data.cache.freeze` / `frames_from`, its training runs, as (seed, frames, completion time) per lung of one
  generation (the time: a run solved again is another run), and (version 2, 2026-12-22) `val_frames`, the frames
  `validate.max_samples` drew. Resume and `evaluation/split.py` read it; a resume keeps its validation frames
  whatever max_samples says now, and a frozen run's resume without the file is refused (no rebuild from a grown
  cache). Runs without it, or with a version-1 file, fall back to the cache as it is now, the subset drawn again
  from their max_samples and seed. Not frozen stays the default (a training may start while its cache grows).
  `signature` leaves the generation and the run times out so that the hashes in RESULTS.md stay valid;
  `fingerprint` adds both (eval column `frames_fingerprint`): compare frame sets with it.
- **Physical geometry in the batch**: `pos` (mm, relative to the hilum), `vol`, `origin`, `box`, for the models on
  coordinates; None in a Batch made by hand (`batch.geometry` raises). Transolver has no padding mask: one call per
  graph size (`models/ragged.py`), never padded. On the Mac `tests/test_models.py` runs its wrapper on a stand-in:
  a pass there says nothing about PhysicsNeMo.
- **GINO** (`models/gino.py`, 2026-12-31): neuraloperator 2.0.0's layers, our forward (pairs from the regular grid,
  `index_add`: the server's torch_scatter has CPU kernels only; no `_metadata` in the state_dict), equal to
  `GINO.forward` (`test_gino_is_neuralops`). Its Fourier weights are complex: `SurrogateModel.to` keeps them so
  (`nn.Module.to(float32)` drops the imaginary part with a warning only). The Mac has no neuraloperator: there its
  tests say "not run", unless `PYTHONPATH` holds a `pip install --no-deps --target` folder with it.
- **Batch.graphs** holds `GraphInfo` (key, load, q per triangle, body force), not the static arrays: losses and
  metrics take the lung from the main process's `StaticStore` (`store[key]`, `store.residual(...)`,
  `store.jacobi(...)`, cached).
- **Fast and fraction models**: eurelaps_lung (>= 0.5.0) gives the airway / vessel trees a material as a per-tet
  stiffness factor on the standard mesh (`fraction`, its prediction preset, x100 at 3.5 mm) or as own tets on a
  refined mesh (`conforming`: refused here by `data/static.require_supported`; `CollapseResidual` has no
  `structure_materials`). `DatasetConfig.model` "fraction" puts the trees as `inputs.<tree>` and the preset before
  the dataset's overrides; static.npz version 2 stores `tet_scale`, `node_log_stiffness` (log of the
  volume-weighted mean around a node), `edge_log_stiffness` (log of the mean over the edge's tets); a version-1 file
  loads as ones / zeros; features v2 add them. Mirror: the factors are per tet and unchanged, but eurelaps_lung
  would rasterise the trees onto the mirrored mesh, so `StaticStore.residual` passes the original's `tet_scale`
  (`tests/test_fraction.py`: mirrored = original to 1e-15). Fast and fraction setups share `fem/setup/`: a fraction
  dataset has its own `setups_dir` / `output_dir` (`*_fraction*.json`). Public fraction lungs in three variants
  (user, 2026-12-17): VeScan trees cut at 4, 6, 8 generations (`*_fraction_g4.json`, `*_fraction.json` = g6,
  `*_fraction_g8.json`), spanning the cohort fits' tree volume (1.6-6.4 % of the lung); `DatasetConfig.variant` goes
  into the lung ids (`..._<side>_g6`), not into patient_id (same split; `split.val_from` accepts an earlier split's
  lung id + `_<variant>`). The cohort's fraction lungs take the fits' trees (`trees_inflated_fitE_v4`). Prediction
  (2026-12-29): `predict.run`'s model is the lung config's own (`lung_model`; `main_predict.py --model`), passed to
  eurelaps_lung's configure; a fraction lung needs a surrogate with the stiffness features (`check_surrogate_model`).
  Test set: `cohort_fem_fraction.json` (gen_cohort_fraction_v1), `cohort_real{,_fit}_fraction.json` (against the
  real lungs at `loo_frac100b` / `fitE_frac100`, the FEM_v4_vessels fits; loo misses karl10, patient_2).
- **Residuals in RAM**: a `CollapseResidual` is ~32 MB (the wall grid); IDC + LUNA16 mirrored ~1900 of them. The
  training's `StaticStore(folders, device_residuals=data.residual_device_cache)` builds each on the CPU and keeps the
  last N on the GPU (LRU, `to_device`, their Jacobi scalings too); `data.residual_cache` bounds the RAM ones and
  `data.static_cache` (256) the lungs of each process (3.5 mm: ~8 MB a lung, a DataLoader worker each); `jacobi` takes the caller's `barrier_floor` to reuse it. Evaluations build
  on the device. Test: `test_losses.test_residual_device_cache`. **RAM check** (2027-01-02): `trainer.check_residual_ram`
  refuses a training whose residuals in RAM (`data.static.residual_ram`: keys x the terms' `residual_variant()`,
  capped by `residual_cache`) exceed `data.residual_ram_fraction` of `runner.memory_limit()` (the cgroup's): past the
  container's 128 GiB it is restarted silently, every job with it (exp1_admissible_fraction unbounded, twice). A term
  or metric that asks the store for a residual must return its (dtype, barrier_floor) from `residual_variant()`.
- **Physics loss**: a graph with a tet at J ≤ 1e-6 has no residual (`J^-2/3`): skipped and counted
  (`skipped_graphs`, `skipped_fraction`; the metric: `undefined`, eval `frames_without_residual`); the `admissibility` term (det F, always finite) brings it back. float32: the residual of a FEM
  state is 1.3e-6 mm (Jacobi-scaled; float64 9.7e-7); two float32 bugs of eurelaps_lung's `torch_physics` were
  fixed there (2026-12-11).
- **Normaliser**: inputs mean / SD per channel, output scale only (mean 0, the clamp acts on mm); fitted on
  `data.normaliser_frames` frames at the start, frozen, in the model's buffers `norm.*`.
- **Splits**: by patient (`patient_id`), stratified by `split.stratify` with the rounding carried across strata;
  `hold_out_dataset` = leave-one-dataset-out; `val_from` = an earlier split's validation set exactly. `split.json`.
- **PhysicsNeMo**: taken are the models (`mgn_physicsnemo`, written against 2.3.0: PyG `Data` only, needs
  torch_scatter, messages `edge_index[0] → [1]` as in mgn_torch; `checkpoint_segments` for the 3.5 mm graphs;
  `bistride_mgn_physicsnemo` raises) and its optimisers via `optim.type: "module:Class"`. Not its losses (the
  physics is the FEM's residual). ReLoBRaLo and SoftAdapt are rewritten from PhysicsNeMo-Sym (numpy, same rules);
  GradNorm is not written. Server, 10 mm: 0.48 s / step and 16.4 GB for 16 graphs x 1200 nodes.
- **Loss balancer**: one `CompositeLoss` call = one balancer step (once per training batch; validation with
  `balance=False`); it sees the raw L_i; a step with a term ≤ 0 or non-finite is not recorded (last multipliers
  reused); a term switched on later starts at λ = 1.
- **Training loop** (vs PhysicsNeMo's MeshGraphNet examples, 2026-12-11): same Adam + exponential decay (ours per
  epoch); ours adds seeding, validation in `eval()` / `no_grad`, clipping with its logged norm, stop on non-finite
  loss / gradient, atomic checkpoints (scheduler, balancer, random states), resume at epoch + 1. Not taken: AMP, DDP,
  `pin_memory`, `torch.compile`.
- **Prediction** (`inference/predict.py`, `main_predict.py`, only predicts: comparisons are `main_evaluate`'s):
  `eurelaps_lung.predict.configure` gives the config; the network replaces only the solve (`find_q0` with a forward
  pass, `write_run` / `make_sequence` with `SurrogateCore`); the load is checked against `LoadModel.forward_level`.
  `fem_setup.mesh_size_mm` is forced to the training lungs' size, and the evaluation predicts with `rebuild=False`
  (`setup_change` is an error): eurelaps_lung rebuilds a setup of another size in place. **Never link a setup into
  a run folder: copy it** (2026-12-15 a linked setup of karl04 was overwritten).
- **PhysicsNeMo → plain torch** (`inference/export.py`): MeshGraphNet 2.3.0 has mgn_torch's layout except the node
  MLP's input order ([aggregated, node]): the first weight's column halves are swapped. Tested in
  `tests/test_inference.py` (4e-7); `--check-lung` compares with PhysicsNeMo on the server. `transolver` →
  `transolver_torch` (2027-01-01): PhysicsNeMo's parameter names kept, the weights pass unchanged (never rename its
  modules); the test holds PhysicsNeMo's recorded output. Model files are publishable (2027-01-02): plain
  values only (`export.plain`, `weights_only=True`; `surrogate.load_state` refuses others outside a run folder), no paths,
  no lung names (`public_source`). GeoTransolver and GINO: not converted yet.
