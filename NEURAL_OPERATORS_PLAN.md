# Neural operator implementation and experimental plan

## Objective

Extend `eurelaps_gnn` with neural operators that predict the three displacement components at every node of the original FEM mesh. Investigate whether global communication improves accuracy far from the hilum and makes the 3.5 mm fraction model more practical.

Reuse the existing FEM datasets, prepared meshes, splits, evaluation runs, and MeshGraphNet checkpoints. Train only new neural operator experiments. Existing MeshGraphNet results and checkpoints are the comparison baselines.

Read `CLAUDE.md`, `NEXT.md`, `RUNBOOK.md`, `configs/README.md`, and section 7.4 of `../lung_collapse/GNN_PLAN.md` before implementing. This plan specifies the proposed sequence; confirm the actual availability of data and checkpoints on the server before starting each experiment. No production FEM generation is required by this plan.

## 1. Data and reference experiments

The following paths are relative to `/home/jovyan/Dataset_Lungs/GNN` on the training server.

| Dataset | Geometry | Existing training cache | Configuration | Reference |
|---|---|---|---|---|
| IDC + LUNA16 | Fast, 10 mm | `cache/gen_v1` | `configs/train/base_luna16.json` | `exp1_luna16`, `exp2_luna16` |
| IDC + LUNA16, g4/g6/g8 | Fraction, 3.5 mm, vessel stiffness x100 | `cache/gen_fraction_v1` | `configs/train/base_fraction.json` | `exp1_fraction`, if a completed checkpoint exists |
| HD/CZ test cohort | Fast, 10 mm | `cache_test/gen_cohort_v1` | `configs/evaluate/cohort_fem.json` | Existing cohort evaluations |
| HD/CZ test cohort | Fraction, 3.5 mm | `cache_test/gen_cohort_fraction_v1`, if available | Fraction evaluation configurations to add | Existing FEM fraction fits and any available MGN checkpoint |

The fast dataset is the first development and architecture-comparison dataset. Its current published reference values (from `results/RESULTS.md`, the same validation and cohort frame sets) are:

| Run | Validation nodal error | Validation ASSD | Cohort nodal error versus FEM | Cohort ASSD versus FEM |
|---|---:|---:|---:|---:|
| `exp1_luna16` (data + mirror) | 2.27 mm | 0.94 mm | 4.28 mm | 1.79 mm |
| `exp2_luna16` (data + physics + mirror) | 2.75 mm | 1.23 mm | 4.57 mm | 2.05 mm |

The historical validation set contains 1,800 frames from 18 lungs; the fast FEM test cohort has 3,187 frames from 16 lungs. Check the original evaluation manifests or CSVs on the server rather than relying solely on the counts. The documented fraction generation was still growing on December 20, 2026 (13,719 runs, median 5 runs per lung). Check its current coverage and the state of `exp1_fraction`; completion of either is currently unverified.

### Reuse and freeze the data

- Use `data.source: "cache"` for all supervised and data-plus-physics runs. Keep the existing generation settings, lung IDs, geometry, material parameters, and FEM labels. Reuse converged frames from partially failed runs under the baseline sampling policy.
- Preserve the exclusions and mirror augmentation from the corresponding baseline configuration. Keep left/right lungs and all g4/g6/g8 variants of a patient on the same side of the split. Use the existing `split.val_from` reference and compare the resulting patient sets to the saved baseline split.
- Inspect `generation.json`, `lungs.json`, the index, and the saved baseline `config_used_train.json`, `split.json`, and `data_seen.jsonl`. Verify frame availability, geometry hashes and versions, and coverage by patient, variant, load and collapse severity. Use the existing run files in place.
- Freeze the eligible runs for every architecture comparison. `data.cache.until` can restrict training runs by completion time; additionally persist the exact training eligibility and validation frame identities (generation, lung ID, seed, frame, and stable run identity). Validation selection currently needs its own snapshot because `validation_items()` does not apply the training cutoff. Resume and offline evaluation must use that saved set. Do not copy FEM arrays into experiment folders.
- Prefer the same data snapshot as the existing baseline if its historical eligibility is recoverable. If the cache has grown and historical training eligibility cannot be recovered, document the difference and use the exact same evaluation frames. Report the comparison as having a common test set with potentially different training data exposure.
- A missing fraction test cache is a coverage limitation. Evaluate at already available fitted loads and on the real collapsed lungs once fraction inference works, if those setups exist. Report missing FEM-frame comparisons as pending; adding further FEM runs is a separate decision.

## 2. Shared model contract

Keep the existing `SurrogateModel`, `MODELS` registry, `GraphDataset`, losses, training loop, and checkpoint structure. Every operator implements `core(batch, x, edge_attr, glob)` and returns a normalized `(sum_i N_i, 3)` tensor in the original node order. The base class handles output scaling to millimetres and the hard zero-displacement constraint at the hilum. This allows the FEM residual and metrics to work on the original mesh without modifications to the physics.

### Phase A — Shared infrastructure

1. Review `types.py`, `data/dataset.py`, `data/features.py`, `data/static.py`, `models/base.py` and `inference/surrogate.py`.
2. Provide explicit, optional geometry tensors in `Batch` for models that require them: position relative to the hilum in physical units, nodal volume weights where needed, and per-graph spatial metadata. Keep the existing normalized feature channels. Apply a consistent physical coordinate scale inside operators that use radius searches or positional embeddings. Avoid hard-coded indices into `x` and coordinate normalization that loses lung size.
3. Use the same sample assembly and batching code for `GraphDataset` and `Surrogate.predict()`. Ensure optional fields move to the device with `Batch.to()`. Keep the flat graph representation for MGN and the physics losses; convert to each operator's representation inside its wrapper. Preserve existing static version 1/2 compatibility.
4. Ensure config inheritance works when changing architecture. `config.merge()` currently recursively merges dictionaries, so an operator config extending `base_luna16.json` would also inherit MGN-specific parameters. Treat a changed `model.type` as a replacement of the model specification, with a regression test that validates the shipped MGN and operator configs. Continue supporting explicit CLI overrides.
5. Add lazy optional imports for new dependencies. Verify the installed PhysicsNeMo 2.3.0 API on the server and select a compatible, pinned `neuraloperator` release before adding the GINO extra in `pyproject.toml` and `env/setup_server.sh`. Avoid upgrading working CUDA/FEM dependencies unnecessarily.
6. Make validation manifests and evaluation signatures generation-aware. Allow evaluating existing MGN checkpoints on the exact new operator frame set if required, using forward passes only. Preserve historical evaluation outputs under their original names.

Acceptance: existing MGN checkpoints load; predictions and loss contracts still pass; both data and physics-only loaders work; existing FEM files are reused without a new preparation or generation stage. Run the existing tests and add targeted regressions for the changed interfaces.

## 3. Implement the architectures

### Phase B — Transolver (first)

Implement `models/transolver.py`, register `transolver`, and import it in `models/__init__.py`. Wrap `physicsnemo.models.transolver.Transolver` for irregular point sets (all volume mesh nodes). Feed the existing normalized local features, including pressure, body-force information, node type, distances and stiffness for fraction meshes. Supply explicit spatial coordinates as positional embeddings. Set output dimension to 3 and use no temporal input for this static equilibrium problem.

- Initial proposed wrapper parameters: `hidden=128`, `blocks=6`, `heads=4`, `slices=32`, `dropout=0`, with activation checkpointing as supported by the installed version. These are starting settings to profile, not tuned values.
- Use `batch.ptr` to split the graphs and restore their original concatenated order. Start with one lung per Transolver call; combine equal-sized graphs if useful. Keep gradients through concatenation. The documented model consumes `(B, N, C)` tensors and does not expose a simple padding-mask argument; only introduce padded batching if the chosen implementation supports masking all relevant slice reductions and attention operations.
- Use the native PyTorch backend (`use_te=False` where supported) for initial portability. Enable Transformer Engine only after verifying compatibility and profiling.
- Smoke-test a full fraction mesh including a large graph. Process all nodes so the FEM loss remains defined.

Reference: [Transolver implementation and forward API](https://docs.nvidia.com/physicsnemo/latest/_modules/physicsnemo/models/transolver/transolver.html).

### Phase C — GeoTransolver

Implement `models/geotransolver.py`, register `geotransolver`. Use the same variable-size batching strategy as Transolver.

- Local functional features: pressure at nodes, node types, stiffness, wall gap/direction, hilum distance, and other relevant local inputs already defined by `FeatureSpec`.
- Geometry context: position, normals, and geometric descriptors. Global context: normalized `batch.globals`, including effective frame load, gravity directions, turn, Poisson ratio and compression limit. Keep a documented feature mapping and test the fraction stiffness signal.
- Start with a hidden size, depth, heads and slice count similar to Transolver. Measure the effect of explicit geometry/global context. Begin with the standard geometry-aware model; its optional multiscale neighbor extraction can be evaluated later if necessary.

Reference: [GeoTransolver API](https://docs.nvidia.com/physicsnemo/latest/physicsnemo/api/models/geotransolver.html).

### Phase D — GINO

Implement `models/gino.py`, register `gino`, using `neuralop.models.GINO`. GINO maps mesh features to a regular latent grid, applies Fourier Neural Operator layers and evaluates the resulting field at mesh nodes.

1. Define `input_geom` and `output_queries` from the exact reference nodal coordinates. Define a per-lung latent grid in one consistent coordinate system, centred at the hilum or bounding box. Keep physical scale and aspect ratio through a fixed physical scale or explicit extent metadata. The graph-kernel radii must be meaningful in millimetres or consistently scaled coordinates.
2. Map all existing node features into the input graph operator. Start with a `32 x 32 x 32` grid, 8 Fourier modes per dimension, hidden width 32 or 48, and 4 Fourier layers; these parameters are proposed initial values. Profile before using a `64^3` grid or 16 modes.
3. Use the native signed-distance field from `CollapseProblem` as an optional latent feature. Resample `wall_grid` with its origin and spacing in the same coordinate system as the latent grid. Store the resampling convention and handle locations outside the available grid explicitly. Add a lung occupancy/mask or lung signed distance if useful; the wall field describes the contact boundary. The geometry is available from the existing setup. Compute any extra latent features or neighbor maps lazily and cache them in a bounded, versioned derived-data store keyed by geometry, mirror flag and grid parameters. No remeshing or FEM solving is necessary.
4. Mirror grid coordinates and fields consistently with `mirror_static`/`mirror_problem`. Test field sampling before and after mirroring. Avoid recomputing the same static grid for each load frame.
5. Start with individual graphs because the documented GINO batch interface assumes shared input and output geometry. Same-lung batches of multiple loads can be optimized later. Check neighborhood coverage, especially boundary nodes, and account for non-uniform node density (e.g. volume-weighted integration where the chosen GNO supports it). Preserve the displacement order and tensor gradients.
6. A lightweight first GINO version can use the mesh geometry and nodal features alone. Add the wall-grid context as a separately documented option if needed for accuracy; compare against the same validation set before committing to expensive production training.

Reference: [NeuralOperator GINO implementation](https://neuraloperator.github.io/stable/_modules/neuralop/models/gino.html).

### Phase E — DeepONet (optional inexpensive baseline)

Implement `models/deeponet.py`, register `deeponet`, in PyTorch. Use a PointNet-style per-node geometry encoder and graph-level pooling as the geometry code. Feed this code and `batch.globals` to the branch network. Feed coordinates and local physical/geometric features to the trunk network. Combine the two representations by a learned basis expansion with three displacement outputs.

Suggested initial width 128, basis dimension 64–128. Use pooling that handles variable node counts and optionally investigate volume weighting. Make the fraction stiffness available to the geometry encoder and trunk. Keep this experiment optional unless a low-cost deployment baseline is useful.

Standalone FNO and Geo-FNO are deferred. They require a separate regular-grid field representation or a cross-patient reference mapping; GINO already provides the relevant mesh-to-grid operator for the primary comparison.

## 4. End-to-end support and validation

### Engineering tests

Extend `tests/test_models.py` and inference tests with focused cases beyond the existing contract:

- Two graphs of genuinely different node counts in one batch; output shape and node ordering, no cross-patient communication, agreement with separate per-graph forward passes in evaluation mode.
- Finite output and backward gradients, zero displacement on clamped nodes, checkpoint save/load, both feature specs v1 and v2, and mirrored samples.
- Sensitivity to load and stiffness inputs; validate that model wrappers actually receive those features, without treating random untrained output as a physical prediction.
- Compatibility with `data_mse`, `physics_residual`, and `admissibility` on existing FEM frames. Check finite gradients on admissible predictions; add an explicit check for inverted tets and monitor how many graphs the residual skips.
- Correct coordinate scale, point permutation behavior, and GINO wall-grid sampling; representation must be identical in training, evaluation and prediction.
- Existing CPU tests and a GPU smoke run in `lunggnn`. Verify optional-library tests run on the server; a skipped model is not a successful GPU test.

### Inference and export

- Native checkpoints already carry model type, parameters and `FeatureSpec`; use `load_model()` to restore each operator. Keep native export with `scripts/export_model.py --keep-type` for operators requiring external libraries. Add model-specific conversion/export only when needed for Slicer deployment. Preserve exact predictions in conversion tests.
- Add metadata for the trained physical model (`fast` or `fraction`), training mesh size(s) and required geometry fields. Ensure evaluation/prediction use compatible setups and rule files. `inference/predict.py` currently limits the public entry point to `fast`; complete fraction routing through the FEM's `configure()` with the fraction preset and required structures. Verify the FEM dependency provides `configure`, `finish` and the required fraction residual support; the currently declared tag may be older than these APIs.
- For GINO, derive the latent geometry from the existing patient setup during inference with identical coordinate/grid conventions. For transfer across mesh resolutions, allow evaluation at explicitly chosen mesh sizes instead of silently forcing the training resolution.
- Add evaluation configurations for the available fraction test setups and existing FEM fits `loo_frac100b`, `fitE_frac100`. Evaluate fast models using the existing fast cohort configs and references `loo_on003`, `fitE_on003`.

### Performance protocol

Use the existing static/residual cache limits, and profile actual batch sizes. Track parameter count, peak allocated/reserved GPU memory, RAM, wall time per step, effective graphs/nodes/frames per second, total training time, and single-lung inference latency. Begin in float32; benchmark mixed precision as a later optimization of neural network layers. Keep FEM residual calculations in their supported precision.

The existing batch size/epoch settings are graph-count based. Prefer an equivalent number of training graph exposures per completed architecture comparison. If a smaller microbatch is required, use gradient accumulation to approximate the baseline effective batch, with correct scaling for short windows, one optimizer and balancer update per effective step, and documented scheduler semantics. Alternatively report the actual optimizer steps, exposures, and time for each architecture. For the fraction model, validate the largest graph (approximately 58k nodes according to the config) before selecting production batch sizes.

## 5. Experimental sequence

The core campaign is three data-only neural operators on the fast dataset, then the most promising operator with physics and on the fraction dataset. The table is ordered to avoid a full factorial sweep. New run names are proposals; add configs only for the stages being implemented.

| Stage | New run | Extend configuration | Training loss | Purpose |
|---|---|---|---|---|
| 1 | `exp_no_transolver_fast` | `exp1_luna16.json` | Same data MSE | First global-attention reference |
| 1 | `exp_no_geotransolver_fast` | `exp1_luna16.json` | Same data MSE | Effect of explicit geometry/global context |
| 1 | `exp_no_gino_fast` | `exp1_luna16.json` | Same data MSE | Graph/spectral operator comparison |
| Optional | `exp_no_deeponet_fast` | `exp1_luna16.json` | Same data MSE | Inexpensive neural operator baseline |
| 2 | `exp_no_<winner>_fast_phys` | `exp2_luna16.json` | Same data + ramped physics | Physics-informed neural operator (PINO) |
| 3 | `exp_no_<winner>_fraction` | `exp1_fraction.json` | Same data MSE | Accurate and efficient fine-mesh prediction |
| 4 | `exp_no_<winner>_fraction_phys` | Fraction data config | Data + physics + admissibility if warranted | Improve the physical quality of fine-mesh predictions |

### Stage 0 — Smoke tests and profiling

Use existing cached data only. For each model complete one short training (1 epoch, e.g. 50 steps, validation on a small fixed subset) and a native checkpoint inference test. Use a separate smoke-test run name. Compare wall-clock step time and memory on both mesh sizes. A production run starts after gradients, checkpoint/resume, batch behavior and evaluation are verified. No FEM worker is started for these experiments.

### Stage 1 — Architecture comparison at 10 mm

Inherit `exp1_luna16.json` to match data loss, exclusions, mirror augmentation, and validation patients. Prefer the existing baseline budget of 100 epochs and 500 steps per epoch with effective batch 16 (recheck the saved run config). For costlier operators, use the same smaller predetermined pilot budget for all three and continue the promising candidates from their own checkpoints. Keep the planned final scheduler consistent from the pilot to the full budget. Compare both at equal exposure and as a function of elapsed time.

Select the winner using validation nodal error, ASSD, error by distance from the hilum, admissibility and throughput. Reserve cohort evaluation for confirmed checkpoints. Existing MGN baselines are loaded for inference only if their published frame sets or metrics need harmonization. There is no reason to repeat IDC-only, mirror, older learning curves, or physics-only MGN trainings for this comparison.

### Stage 2 — Physics-informed operator

Train the best fast operator using the existing FEM labels and the existing residual, with the same physics weight schedule used by `exp2_luna16` (0 to 0.1 over 20 epochs) for the initial controlled comparison. Keep track of inverted/skipped graphs, barrier violations and wall diagnostics. If the physical accuracy is poor, investigate the existing admissibility term or a smaller physics weight (0.01–0.03) on the operator before running more experiments. Record any such loss change separately. The validated data-only operator checkpoint can also be used for a later fine-tuning experiment if computational cost is important; label it as fine-tuning when comparing with the from-scratch reference.

Physics-only training is optional research rather than a required stage. The input `data.source: "loads"` is already implemented, but supervised FEM frames are available and are the main resource to exploit in this campaign.

### Stages 3–4 — Fraction at 3.5 mm

Use eligible runs already in `gen_fraction_v1`, including all three tree variants. Begin with the fast campaign winner and perform a memory and throughput pilot on the largest current fraction meshes before selecting the configuration. Train a second operator only if it answers a distinct question (e.g. Transolver is significantly more efficient than GINO at this mesh size, or GINO materially reduces error farther from the hilum).

If the existing `exp1_fraction` is complete, use it for the direct comparison. If no trained fraction MGN is available, compare operators against the cached fraction FEM reference and document the missing MGN comparison; leave old MGN training decisions to the user. Match the baseline fraction validation subset where available; evaluate on the full fixed validation set as an offline step if memory/time permits. Keep `features.version: 2` and preserve vessel stiffness. Do not use the fast cohort as a replacement for the fraction test cohort.

Train the same fraction operator with physics only if the initial fraction data-only results justify it. Use the existing data and residual and choose a schedule based on validation performance. Explicitly record the loss definition, number of admissible residual evaluations and computational cost.

### Optional — Transfer, learning curves and data efficiency

Perform these only after the core campaign, using the existing caches:

- Pretrain on 10 mm fast lung data using feature spec v2 (zero stiffness on fast lungs), then fine-tune on 3.5 mm fraction labels using the same operator. Compare with fraction training from scratch at identical fraction exposure. Treat this as transfer across resolution **and physical model**, with explicit model/stiffness context. The fast dataset and the fraction dataset solve different physical models, so their errors cannot establish resolution independence on their own.
- For a pure resolution study, use existing meshes of the same patients and physical model at multiple resolutions and matching loads if they are available. Evaluate on the target FEM mesh. If such matched data are absent, defer the study; it would require additional FEM data.
- Learning curve for the winning operator only, with nested `data.split.train_patients` subsets (e.g. 120, 250, all), fixed validation set, and identical training schedule. Use existing data without new FEM generation.

## 6. Evaluation and reporting

For each completed architecture, evaluate the `best` checkpoint using the existing `main_evaluate.py` pipeline. New evaluation names should include the campaign and dataset to keep prior CSVs and prediction directories intact. Pass an explicit list of the newly trained run folders via `--set runs=...` to avoid accidentally evaluating unrelated models or mixing fast and fraction checkpoints.

1. Validation against cached FEM frames (`configs/evaluate/val.json` for fast, fraction variant when implemented).
2. Test cohort against its own cached FEM frames, if present.
3. Test cohort against real collapsed lungs at the existing FEM-fitted loads.
4. Test cohort at real target collapse volume using the existing leave-one-out FEM E values; track both prediction errors and the fraction of cases where the requested volume is achieved.

Report nodal mean/p95/max displacement error, ASSD, collapse percentage error, admissibility (inverted tets and below-phi tets), wall penetration/out-of-grid points, residual and skipped-graph coverage, error by hilum distance, per-patient errors, training/inference efficiency and peak memory. Across mesh resolutions, additionally consider volume-normalized or volume-weighted measures because raw tet counts and unweighted node errors depend on discretization.

Compare only matching FEM model, frame sets and patients when claiming paired improvements. Include unsuccessful volume searches and common-patient coverage. Use patient-level paired statistics for cohort comparisons, and avoid using the cohort as an architecture or hyperparameter tuning set. Maintain `results/runs.json` and result CSVs through the existing `scripts/collect_results.py` and `scripts/results_tables.py` workflow; keep the prior results intact.

## 7. Deliverables and acceptance checklist for Claude Code

- [ ] Shared data/model interface supports ragged inputs, equal-size batched inputs, and all existing MGN calls.
- [ ] Transolver, GeoTransolver and GINO are registered, configurable and tested; DeepONet is optional.
- [ ] Training configs use cache-only sources, reuse the baseline splits and freeze the eligible frame sets. Config inheritance and resume verified.
- [ ] Native checkpoint evaluation, export and inference work for each operator, with explicit model metadata and correct geometry preprocessing.
- [ ] Existing fast and fraction MGN checkpoints and data remain usable, with no new production FEM solves.
- [ ] GPU smoke and profiling results exist for each core operator before full training.
- [ ] Completed fast architecture comparison, physics-informed run of the winner, and fraction campaign using available FEM runs, with missing coverage clearly recorded.
- [ ] `README.md`, `configs/README.md`, and `NEXT.md` document the added models, parameters, dependencies and actual experiment status. Results are collected through the existing workflow.

Implementation scope is incremental. Complete each engineering phase with its tests and runnable config before proceeding. Training jobs are separate from implementation; report the commands and resource estimates after the smoke tests so the full runs can be queued on the server.
