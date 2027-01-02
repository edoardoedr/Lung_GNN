# Configs

JSON files read into dataclasses (`eurelaps_gnn/config.py`, and each component's `Params`). Unknown keys are
errors; keys starting with `_` are comments; `"extends": "base.json"` merges a parent (the child wins, lists are
replaced; a `model` of another `type` replaces the parent's whole, params included); `--set a.b=1 loss.terms.1.weight=0.3` overrides (JSON values, list items by index); relative paths are
relative to the file. Each run writes `config_used_<stage>.json`.

## generate.json (GenerateConfig): what a run is

Changing anything here needs a new cache generation name (`data.cache.generation`).

| Key | Default | Meaning |
|---|---|---|
| `frames` | 10 | load ramp lam = k / frames, k = 1..frames; each frame a sample |
| `max_solve_s` | 60 | `solver.max_solve_s` of every frame (`generate_fraction.json`: 600, the 3.5 mm mesh) |
| `seed` | 0 | scrambling of the Sobol sequences (with the lung id) |
| `sampling.E_Pa` | [160, 16000] | log-uniform E [Pa] at the lung's tissue density (200 kg/m³) → s_g = ρ̄gL/E (`generate_fraction.json`: [40, 16000]) |
| `sampling.q0` | [0.1, 1.5] | log-uniform q0 = p0/E (`generate_fraction.json`: [0.1, 3.0], calibrated on the cohort's fraction fits) |
| `sampling.reference` | "supine" | position of the CT (a name or [x, y, z] LPS) |
| `sampling.collapse` | {supine 0.5, lateral_up 0.3, cone 0.2} | weights of the collapse positions: supine, prone, lateral_up / lateral_down (this lung up / down), cone. The order of the keys counts (cumulative shares: the same seed, another position); a generation refuses another order |
| `sampling.cone_deg` | 30 | "cone": uniform on a cap of this angle around supine or lateral_up |
| `sampling.tilt_x_deg` | [-20, 20] | "cone": head-up / down tilt (rotation about x) |
| `sampling.turn` | {inflated 1.0} | `physics.gravity.turn` weights. `inflated`: the patient is turned with the lung inflated, then collapses (eurelaps_lung's model); `collapsing` (gravity turned during the collapse, its model before 2026-12-02) is not part of the data (2026-12-14: gen_v1 had 20 %, dropped by `scripts/rebase_generation.py`) |
| `sampling.nu` | 0.30 | ν, or [lo, hi] uniform |
| `lung_overrides` | [] | `--set` items on every lung.json (part of the generation: no machine settings) |

## train/*.json (TrainConfig)

| Key | Default | Meaning |
|---|---|---|
| `output_dir`, `run_name` | runs, run | run folder `output_dir/run_name` (logs, metrics, checkpoints); a folder that holds a run already is refused unless `--resume` |
| `device` | null | null: cuda > mps > cpu |
| `threads` | null | CPU threads of the training process (null: available CPUs / 4; the DataLoader workers use 1 each). Available CPUs = the container's CPU quota, not `os.cpu_count()` |
| `dtype` | float32 | float32 / float64 (not on mps) |
| `seed` | 0 | |
| `data.source` | online | `online` (starts the generator workers, reads the cache), `cache` (read only), `loads` (physics only: loads drawn on the fly, no FEM; validation from the cache) |
| `data.lungs` | [] | globs of prepared lung folders (with static.npz) |
| `data.exclude` | [] | lung ids (base.json: the expiration-like CTs of the IDC QC, 2026-12-14) |
| `data.split.by` | patient | the two lungs of a CT on the same side (only value) |
| `data.split.val_fraction` | 0.15 | fraction of the patients in validation |
| `data.split.stratify` | [dataset, side] | strata of the patient draw |
| `data.split.hold_out_dataset` | null | leave-one-dataset-out: this dataset is the validation |
| `data.split.train_patients` | null | learning curve (GNN_PLAN.md 12.3): only the first k training patients of a fixed order (`split.json` `train_order`: shuffled per dataset with `seed`, interleaved so that every prefix keeps the datasets' proportions). The subsets of k = 10, 20, 40 are nested and the validation set is the same for all; null: all |
| `data.split.seed` | 0 | |
| `data.split.val_from` | null | an earlier run's `split.json`: its validation patients are the validation set, exactly (an error if one of them or one of their lungs is missing); every other patient trains, new datasets included (`train/base_luna16.json`: exp1_v1's validation patients, so the val errors compare with the IDC-only runs). Not with `hold_out_dataset`. A resumed run whose split would change (`data.lungs` matching new lungs) is an error |
| `data.cache.dir`, `data.cache.generation` | cache, gen_v1 | the cache generation folder |
| `data.cache.until` | null | source `cache`: only runs finished before this unix time (reproducible) |
| `data.cache.max_runs_per_lung` | null | ... or only the first k runs of each lung |
| `data.cache.freeze` | false | source `cache`: the runs eligible at the start are the training's to its end, saved in `<run>/frames.json` (false: the runs finished meanwhile enter at each epoch). The validation frames are fixed and saved in it either way (`val_frames`: the ones `validate.max_samples` drew); a resume and `against: "split"` evaluations use the file. A frozen run does not resume without its file |
| `data.cache.frames_from` | null | a `frames.json` (a frozen run's, or made by `scripts/freeze_frames.py` from a training that did not freeze): exactly its training runs and validation frames, to compare architectures on the same data. An error if the cache is another generation, a run of it is gone or was solved again, or the validation lungs are not this split's. Not with `until` / `max_runs_per_lung` |
| `data.generate.config` | ../generate.json | the generation law |
| `data.generate.workers` | 2 | worker processes |
| `data.generate.device` | null | `solver.device` of the workers (null: the FEM's standard) |
| `data.generate.python` | null | interpreter of the workers (e.g. the FEM's env), null: this one |
| `data.generate.solver_cache` | 4 | lungs whose solver a worker keeps |
| `data.generate.val_runs_per_lung` | 10 | runs (seeds 0..k-1) of each validation lung: the fixed validation set |
| `data.generate.target_runs_per_lung` | 200 | the workers stop when every training lung has them (null: never) |
| `data.generate.threads` | null | torch threads per worker (null: available CPUs / workers) |
| `data.warmup.runs_per_lung` | 5 | runs per training lung before the training starts |
| `data.warmup.timeout_s` | null | |
| `data.sampler.recent_fraction`, `recent_runs` | 0.7, 20 | share of the draws from the lung's last runs |
| `data.sampler.keep` | [ok, failed] | run statuses used (failed runs keep their converged frames) |
| `data.sampler.max_wall_penetration_mm`, `min_J_margin` | null | optional frame filters (J_min ≥ φ + margin) |
| `data.steps_per_epoch` | 2000 | batches per epoch (the data keep growing) |
| `data.augment.mirror` | false | left ↔ right mirror (an ablation) |
| `data.batch_graphs` | 16 | graphs per batch |
| `data.loader_workers` | 4 | DataLoader processes |
| `data.curriculum` | null | source `loads`: `{"lam": {"from": 0.2, "to": 1.0, "epochs": [0, 50]}}` |
| `data.normaliser_frames` | 2000 | frames for the normalisation statistics |
| `data.residual_device_cache` | 256 | FEM residuals (physics loss and metrics) kept on the GPU, the last used (LRU); each is built once in RAM and copied to the GPU on use (~32 MB, mostly the wall grid: ~1900 residuals for IDC + LUNA16 mirrored would be 60 GB). null = all on the GPU (their Jacobi scalings follow the same LRU) |
| `data.residual_cache` | null | FEM residuals kept in RAM (LRU; null = all). ~32 MB at 10 mm, more at 3.5 mm; a rebuild ~1 s at 10 mm. A physics loss on the fraction lungs (~5300 mirrored) needs a bound |
| `data.residual_ram_fraction` | 0.5 | At the start (and on resume) the training estimates the RAM of its residuals (lungs x mirror x the terms' residual variants, capped by `residual_cache`; the size from 3 residuals built then) and refuses to start above this fraction of the RAM limit (the container's cgroup: 128 GiB on the server), naming the `residual_cache` that fits. null = no check. 2027-01-02: exp1_admissible_fraction unbounded filled the container, which was restarted twice |
| `data.static_cache` | 256 | prepared lungs kept per process (LRU; the main process and every DataLoader worker its own). ~535 B per node: 0.6 MB at 10 mm, ~8 MB at 3.5 mm (mirrored: as much again); a reload ~10-20 ms at 10 mm. Unbounded, the 3.5 mm set would be ~40 GB per worker |
| `features.version` | 1 | FeatureSpec (`data/features.py`): 1; 2 = 1 + `stiffness` on nodes and edges (log of the fraction model's per-tet factor around the node / on the edge; 0 for a fast lung): the fraction-model trainings |
| `model` | mgn_torch | `{"type", "params"}` (below) |
| `loss.terms` | data_mse | list of `{"type", "weight", "params"}`; weight a number or `{"schedule": "linear", "from", "to", "epochs": [a, b]}` / `{"schedule": "step", "epochs", "values"}` |
| `loss.balance` | null | adaptive multipliers on top of the weights: `{"type": "relobralo" \| "softadapt", "params"}` (below); total = Σ w_i(epoch) λ_i L_i, training only (the validation loss is unbalanced) |
| `optim.type`, `lr`, `lr_final`, `epochs`, `clip`, `weight_decay` | adam, 1e-4, 1e-6, 200, 1.0, 0 | `adam` \| `adamw` \| `"module:Class"` (any torch-style optimiser, e.g. of `physicsnemo.optim`); exponential decay lr → lr_final per epoch; `clip` null: no clipping (the gradient norm is logged anyway, `train/grad_norm`) |
| `optim.params` | {} | extra constructor arguments, e.g. `{"fused": true}`, `{"betas": [0.9, 0.99]}` |
| `validate.every_epochs`, `metrics`, `max_samples` | 1, [nodal_error, collapse_percent_error, admissibility], null | max_samples: a random subset of the validation frames (the training seed), drawn once and saved in `frames.json` (a resume keeps it, whatever the value now) |
| `checkpoint.keep`, `best_by` | [last, best], val/nodal_error_mean | |

### Models (`model.type`)

| Type | Params (default) |
|---|---|
| `mgn_physicsnemo` | hidden 128, blocks 15, mlp_layers 2, aggregation sum, activation silu, checkpoint_segments 0 (> 0: gradient checkpointing of the processor in that many segments, a divisor of blocks: less GPU memory for the 3.5 mm graphs, more time) |
| `mgn_torch` | hidden 128, blocks 15, mlp_layers 2, activation silu, aggregation sum \| mean |
| `bistride_mgn_physicsnemo` | not available yet |
| `transolver` | PhysicsNeMo's Transolver (attention between learned groups of nodes: every node sees the whole lung; no edges). hidden 128, blocks 6, heads 4 (a divisor of hidden), slices 32, mlp_ratio 4, activation gelu, dropout 0, coord_scale_mm 100 (the coordinates relative to the hilum, one scale for every lung), checkpoint_ratio 0 (share of the blocks with activation checkpointing: less GPU memory, more time). Starting values, not tuned |
| `transolver_torch` | the same Transolver in plain torch (no PhysicsNeMo: 3D Slicer; what `export_model.py` makes of a `transolver` run). The same keys without checkpoint_ratio; activation silu \| relu \| gelu |
| `geotransolver` | PhysicsNeMo's GeoTransolver: Transolver's blocks made GALE, in each block the slices also attend (cross-attention) to context tokens of the geometry and of the globals, mixed with the self-attention by a learned gate. Transolver's keys and defaults, plus: attention "GALE" (or "GALE_FA", "GALE_FPP"), state_mixing "weighted", geometry_channels true (the geometry context = the coordinates / coord_scale_mm + the spec's static channels: node type, normal, hilum distance, wall gap / direction, v2 stiffness; false: the coordinates only), global_context true (the globals as one token), local_features false (multi-scale ball-query features of the neighbours' coordinates, warp; needs geometry_channels false), local_radii_mm [5, 25], local_neighbors [8, 32] (one per radius), local_hidden 32. Starting values, not tuned |
| `gino` | GINO (neuraloperator 2.0.0's layers): a graph kernel integral from the nodes to a regular latent grid, Fourier layers on the grid, a second integral back to the nodes. hidden 32 (channels of the Fourier layers), blocks 4 (Fourier layers), modes [8, 10, 12] (per axis x, y, z, both signs counted), grid [24, 30, 40] and spacing_mm 10 (the same box in mm for every lung, centred on its bounding box; a larger lung is an error), in_radius_mm 20, out_radius_mm 15 (≥ spacing_mm), in_mlp [80, 80, 80], out_mlp [128, 128] (hidden widths of the two kernels), embed 8 (frequencies of the coordinate embedding), volume_weights true (input mean weighted by the nodal volumes), occupancy true (the share of the ball filled by the lung as a latent channel), out_weighting "half_cos" (the output kernel fades at its radius: `bump`, `quadr`, `quartic`, `octic`; null: cut, a discontinuous displacement), fno_norm null (`group_norm`, `instance_norm`), checkpoint false (activation checkpointing of the two integrals: less GPU memory, more time). Starting values, not tuned |

### Losses (`loss.terms[].type`) and metrics (`validate.metrics`)

| Type | Params (default) |
|---|---|
| `data_mse` | scale_mm 10, surface_weight 1 |
| `physics_residual` | scaling jacobi \| none, scale_mm 10, barrier_floor 1e-3, dtype null |
| `admissibility` | margin 0.01 |
| metrics | `nodal_error`, `collapse_percent_error`, `surface_distance` (ASSD of the predicted vs the FEM's deformed surface, mm), `admissibility`, `physics_residual` (barrier_floor 1e-3; `undefined` = the share of graphs with an inverted tet, left out of `mean_mm`) |

### Loss balancers (`loss.balance.type`)

Rewritten from PhysicsNeMo-Sym's meta-losses (same rules and defaults), `losses/balance.py`. The multipliers sum
to the number of active terms, are logged as `train/lambda/<term>`, and are saved in the checkpoint.

| Type | Params (default) | Rule |
|---|---|---|
| `relobralo` | alpha 0.95, rho_mean 0.99, temperature 1, eps 1e-8 | λ = α[ρ λ_prev + (1−ρ) bal(t, 0)] + (1−α) bal(t, t−1), bal(t, t') = m softmax(L(t) / (T L(t'))), ρ ~ Bernoulli(rho_mean); paper: 0.999, 0.999, 0.1 |
| `softadapt` | beta 1, smoothing 0, eps 1e-8 | λ = m softmax(β L(t) / L(t−1)); smoothing > 0 compares moving averages (batch noise) |

## evaluate/*.json (EvaluateConfig): main_evaluate.py

Trained runs on test lungs, e.g. the 16 cohort patients, HD and CZ apart. `against: "fem"` (`evaluate/cohort_fem.json`,
GNN_PLAN.md 12.1): every frame of the test lungs' own runs, made first by `main_generate.py` into a generation of
their own with the training's law (README, stage 4). `against: "real"` (`cohort_real.json`, `cohort_real_fit.json`;
12.2): each test lung with a real collapsed lung predicted as `main_predict.py` does (into its
`output_dir/runs/<real.run_name>/`, with its existing setup: never rebuilt) and compared with it (ASSD, mean, p95);
the FEM runs already in the patient's folder (`real.fem_runs`) beside, no FEM solve. `against: "split"`
(`evaluate/val.json`): each run on the frames of its own split (`split.json`; its lungs, cache and generation from
`config_used_train.json`: `lungs` and `cache` unused): `val`, the held-out patients (they chose the best checkpoint:
a validation error, not a test error), or `train`; the comparison gives each run's frame set (runs with the same
split share it). The test lungs' runs go to a cache folder of their own (`cache_test`), never beside the training
generations: a training reads only its `data.cache.generation` and its `data.lungs`, the separate folder makes it
impossible to point one at them.

| Key | Default | Meaning |
|---|---|---|
| `against` | fem | fem \| real \| split |
| `split` | val | against split: val \| train (with `max_frames`) |
| `real.collapse` | "target" | "target" (the real lung's collapse %: q0 searched by the network), a %, or null (q0 of `real.from_fit`) |
| `real.from_fit` | null | E (ν, density; q0 with collapse null) of the patient's run `output_dir/runs/<from_fit>`: `loo_on003` = the FEM's leave-one-out E (the fair prediction: rules.json was fitted on all 16), `fitE_on003` = its fit |
| `real.params` | null | an E rule file instead (null and no from_fit: eurelaps_lung's rules.json) |
| `real.overrides` | [] | eurelaps_lung `--set` items (e.g. `physics.gravity`) |
| `real.run_name` | null | the predictions' run folder name (null: `gnn_<name>_<run>`) |
| `real.fem_runs` | [] | FEM runs of the patient whose errors are listed beside the network's (e.g. loo_on003, fitE_on003) |
| `runs` | [] | training run folders (globs; those with `checkpoints/`), each evaluated with its own features |
| `checkpoint` | best | best \| last |
| `name` | test | results in `<run>/eval/<name>/` (frames.csv, summary.json) |
| `output_dir` | null | the comparison of the runs in `<output_dir>/<name>/comparison.{csv,json}` (null: console only) |
| `lungs`, `exclude` | [], [] | globs of prepared test lungs; lung ids left out |
| `groups` | {} | `{group: [lung-id globs]}` (fnmatch): tables and comparison per group (cohort: HD `cohort_karl*`, CZ `cohort_patient_*`) |
| `cache.dir`, `cache.generation` | cache, gen_v1 | against fem: the test lungs' generation (cohort: `cache_test/gen_cohort_v1`) |
| `cache.max_runs_per_lung`, `cache.until` | null | only the first k runs of each lung / those finished before a time |
| `generate` | ../generate.json | the settings of that generation (checked against its generation.json) |
| `max_frames` | null | a random subset (`seed`) of the frames; null: all |
| `metrics` | [collapse_percent_error, admissibility] (val.json, cohort_fem.json: + surface_distance) | per-frame metrics besides the nodal error (`physics_residual` too, slower) |
| `device`, `threads` | null, null | null: cuda > mps > cpu; CPUs / 4 |
| `batch_graphs`, `loader_workers` | 16, 4 | |
| `allow_training_patients` | false | a test lung of a run's training patient (its split.json) is an error |
| `seed` | 0 | the `max_frames` subset |
| `frames` | null | against split val: a `frames.json` whose validation frames every run is evaluated on (null: each run's own), e.g. the existing MeshGraphNets on an operator's frames |

## datasets/*.json (DatasetConfig)

| Key | Default | Meaning |
|---|---|---|
| `name` | dataset | lung ids are `<name>_<patient>` (kind surfaces: `<name>_<patient>_<side>`), patient ids `<name>/<patient>` |
| `kind` | eurelaps_configs | `eurelaps_configs` (lungs given by eurelaps_lung configs: the cohort) or `surfaces` (public CTs: lobe and tree surfaces per patient) |
| `sources[].configs` | [] | globs of eurelaps_lung configs |
| `sources[].overrides` | [] | `--set` items, `{patient}` replaced |
| `sources[].side` | null | left / right; null: from the geometry (the hilum is medial) |
| `sources[].steps` | [ct, geometry, hilum, fem_setup] | eurelaps_lung steps run when problem.npz is missing |
| `surfaces.root` | (required) | folder of the patient folders (one folder of `.vtk` surfaces per patient) |
| `surfaces.patients` | ["*"] | globs of patient folder names |
| `surfaces.ct` | null | the CT, `{patient}` replaced (the `ct` step: density, LAA%-950 → barrier φ) |
| `surfaces.sides` | [left, right] | the lungs of each patient |
| `surfaces.lobes` | TotalSegmentator names | `{left: [...], right: [...]}`: the lobe surfaces whose union is the lung |
| `surfaces.structures` | airways, arteries, veins | the trees (hilum, clamp; for model fraction also the stiffened trees): {tree: file}, relative = in the patient's surface folder, absolute with `{patient}` replaced = elsewhere (the `*_fraction.json`: VeScan's trees cut at 6 generations, `<results>/{patient}/final_export_<tree>/clipped_surface.vtk`) |
| `surfaces.template` | (required) | eurelaps_lung config of a new patient (`lung_collapse/configs/templates/new_patient.json`: inflated lung only, mesh 10 mm) |
| `surfaces.overrides` | [] | `--set` on it, `{patient}` / `{side}` replaced (`physics.emphysema` is required by the barrier) |
| `surfaces.setups_dir` | (required) | `<setups_dir>/<lung_id>/`: merged surface + `merge.json`, `eurelaps_config.json`, the eurelaps_lung output (ct, geometry, hilum, fem/setup); reused when present |
| `surfaces.steps` | [ct, geometry, hilum, fem_setup] | eurelaps_lung steps run when problem.npz is missing |
| `surfaces.merge_spacing_mm` | 1.0 | grid of the lobe union (masks → closing → largest component → isosurface) |
| `surfaces.merge_closing_mm` | 5.0 | closing radius: fills the gaps along the fissures. Other merge settings than a setup's `merge.json`: that lung is merged, set up and prepared again |
| `surfaces.merge_closing_retry_mm` | [3.0] | closing radii tried in turn when the geometry step refuses the union (ACVD / Netgen cannot mesh a narrow gap or fold; on the IDC lungs neither 3 nor 5 mm meshes every lung, 2026-12-14; the two unions differ on < 1 % of the surface, volume 0.1-0.3 %); `merge.json`: the closing used and the rejected ones; `qc_lungs.py` notes it |
| `surfaces.merge_sigma_vox` | 1.0 | Gaussian smoothing of the union before the isosurface [voxels] |
| `output_dir` | lungs | where the prepared lungs go (test lungs in their own folder) |
| `sign_check` | true | one FEM solve per lung (sign + "a solve converges") |
| `model` | fast | eurelaps_lung model of the lungs: `fast` (the lung alone) or `fraction` (airways, arteries, veins as a per-tet stiffness factor: eurelaps_lung's preset, x100 on the 3.5 mm mesh; the trees are `inputs.<tree>` = `surfaces.structures`, or the config's `inputs.structures` for kind eurelaps_configs). Its overrides come before the dataset's own (which win: no `fem_setup.mesh_size_mm` there). `conforming` is not covered by the GNN |
| `variant` | "" | appended to the lung ids (`<name>_<patient>[_<side>]_<variant>`) and to the prepare's folder `_prepare/<name>_<variant>`; not to `patient_id` / `dataset`, so the variants of a patient fall in the same split (2026-12-17: the fraction trees cut at 4, 6, 8 generations, `g4` / `g6` / `g8`: `*_fraction_g4.json`, `*_fraction.json`, `*_fraction_g8.json`) |
| `tags` | {} | `{tag: [lung or patient ids]}`: written in each lung's `prepare_report.json` (`tags`), read by the splits' meta and `qc_lungs.py` (e.g. `emphysema`); `_` keys are comments |
