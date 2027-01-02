# eurelaps-gnn

A graph neural network surrogate of the lung-collapse FEM of [`eurelaps_lung`](https://github.com/edoardoedr/lung_collapse):
given an inflated lung and a load (uniform pleural pressure / E, gravity slope, patient positions, ν, compression limit),
it predicts the nodal displacement of the collapsed lung, as the FEM does but in milliseconds and differentiable.

The plan, the decisions and their reasons are in `GNN_PLAN.md` of the `lung_collapse` repository.

## Principle

- **The network sees what the FEM sees.** Inputs are the dimensionless load (q0 = p0/E, s_g = ρ̄gL/E, gravity
  directions, turn, ν, φ) and the geometry; the conversion from a collapse % or a pressure happens outside.
- **Gravity is the FEM's own code**: the features call `eurelaps_lung.config.released_direction` and
  `eurelaps_lung.fem.load.gravity_terms`, as `LoadModel` does (tested bit for bit).
- **The physics loss is the FEM's own residual**: `eurelaps_lung.fem.torch_physics.CollapseResidual`
  (material, follower pressure, barrier, body force, smooth-field wall).
- **Online data**: the list of lungs is static; the training starts FEM workers that solve random loads while
  it trains and keep every run in a cache, so nothing is solved twice.

## Install

Server (training env `lunggnn`: conda + torch 2.13 CUDA 12.9 + PhysicsNeMo 2.3.0 + PyG + eurelaps_lung[server]
editable + this package editable):

```bash
bash env/setup_server.sh [--lung-collapse /home/jovyan/Lung_project/lung_collapse] [--cuda cu129|cu130] [--force]
conda activate lunggnn
python env/check_env.py            # GPU, torch_scatter, PhysicsNeMo MGN forward/backward (time, memory), FEM libraries
python tests/test_models.py        # the contract test, mgn_physicsnemo included
```

Elsewhere (e.g. the Mac, no PhysicsNeMo):

```bash
pip install -e <path>/lung_collapse[vtk,torch]   # the FEM (editable while both are developed)
pip install -e . --no-deps        # the pin eurelaps-lung @ git tag would replace the editable clone
pip install -e ".[physicsnemo]"   # only where PhysicsNeMo 2.3.0 runs (torch >= 2.13, torch_scatter)
```

## Stages

```bash
# 1. prepare lungs (once): eurelaps_lung config -> lungs/<lung_id>/{lung.json, static.npz, prepare_report.json}
python main_prepare.py --config configs/datasets/idc_{spie_aapm,nsclc_rg,anti_pd1}.json --workers 8  # public CTs
python main_prepare.py --config configs/datasets/idc_spie_aapm.json --lungs CT-Training-BE001   # one patient
python main_prepare.py --config configs/datasets/cohort_v3.json            # the 16 patients, as test lungs
python main_prepare.py --config configs/datasets/idc_{spie_aapm,nsclc_rg,anti_pd1}_fraction{,_g4,_g8}.json --workers 6
    # the fraction model (trees x100, 3.5 mm; dataset key "model") in three tree variants (key "variant", in
    # the lung ids, not in the patient): VeScan's trees cut at 4, 6, 8 generations (g4, g6 = *_fraction.json, g8);
    # lungs_fraction/ and fem_setups_fraction/ (the 10 mm data untouched); luna16_fraction*.json the same,
    # cohort_fraction.json the fits' trees
    # console: one line per lung ([k/N] lung ok / FAILED <step>: <error>, ETA); the rest in
    # <output_dir>/_prepare/<dataset>/logs/{prepare.log, lungs/<lung_id>.log} (--verbose: on the console too)
    # --workers N: N lungs at a time, a process each (mostly single-core CPU work; ~2 GB of memory each)
python scripts/prepare_status.py /home/jovyan/Dataset_Lungs/GNN/lungs [--watch 30] [--all]   # from another terminal
python scripts/qc_lungs.py --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs/*' --setups /home/jovyan/Dataset_Lungs/GNN/fem_setups --csv qc.csv
                                    # flags (density, volume, LAA, merge, nodes, sign), failed lungs, patients to check

# 2. (optional) fill the cache without training; main_train.py with data.source "online" does it itself
python main_generate.py --config configs/generate.json --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs/*' \
    --cache /home/jovyan/Dataset_Lungs/GNN/cache --generation gen_v1 --workers 4 --device cuda
python main_generate.py --config configs/generate.json --show <lung folder> 12     # a run's config + FEM command
python scripts/cache_status.py /home/jovyan/Dataset_Lungs/GNN/cache/gen_v1 [--watch 60]   # runs, runs/h, failures by q0
python scripts/rebase_generation.py /home/jovyan/Dataset_Lungs/GNN/cache/gen_v1 --config configs/generate.json [--apply]
                                    # after a change of configs/generate.json sampling: keep the runs drawn identically, drop the rest

# 3. train: one experiment = one config
python main_train.py --config configs/train/exp1_data.json
python main_train.py --config configs/train/exp2_data_phys.json --set loss.terms.1.weight=0.3 run_name=exp2_w03
python main_train.py --config configs/train/exp1_data.json --resume
python scripts/run_queue.py configs/queues/night_a.txt      # trainings one after the other (a line each; editable while it runs)
python scripts/train_status.py /home/jovyan/Dataset_Lungs/GNN/runs [--watch 300]   # state, epochs, ETA, val errors of every run
python scripts/eval_frames.py /home/jovyan/Dataset_Lungs/GNN/runs/<run_name> [--checkpoint best|last] [--split val|train]
                                    # a row per frame (eval/frames_<split>_<checkpoint>.csv), worst frames, by position / q0 /
                                    # lung / distance to the hilum

# 4. test on lungs never trained on (the cohort: HD and CZ apart), every network, two ways:
#    against the FEM: every frame of the test lungs' own runs (made first, the training's law)
python main_generate.py --config configs/generate.json --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs_test/*' \
    --cache /home/jovyan/Dataset_Lungs/GNN/cache_test --generation gen_cohort_v1 --target 20 --workers 4 --device cuda
python main_evaluate.py --config configs/evaluate/cohort_fem.json [--set runs='["/home/jovyan/Dataset_Lungs/GNN/runs/exp1_v1"]']
#    the fraction model: lungs_test_fraction, generation gen_cohort_fraction_v1 (configs/generate_fraction.json),
#    configs/evaluate/cohort_fem_fraction.json; against the real lungs cohort_real{,_fit}_fraction.json
#    against the real collapsed lungs: each patient predicted (main_predict's way) and compared with its real lung,
#    the FEM's own runs of the patient (loo_on003, fitE_on003) beside; no cache needed
python main_evaluate.py --config configs/evaluate/cohort_real.json        # prediction: real collapse %, E of loo_on003
python main_evaluate.py --config configs/evaluate/cohort_real_fit.json    # at the FEM fit's E and q0 (fitE_on003)
#    on each run's own validation patients (split.json; its lungs and cache): one table of every run, per dataset
python main_evaluate.py --config configs/evaluate/val.json [--set split=train max_frames=5000]
                                    # per run eval/<name>/{frames.csv | real.csv, summary.json}; a comparison of the runs

# 5. predict (eurelaps_lung's main_predict.py with the network in place of the FEM; same arguments and outputs)
python scripts/export_model.py /home/jovyan/Dataset_Lungs/GNN/runs/exp1_v1 [--check-lung <a prepared lung folder>]
                                    # -> runs/exp1_v1/export/exp1_v1_best.pt: plain torch + training ranges (3D Slicer)
python main_predict.py --gnn runs/exp1_v1/export/exp1_v1_best.pt --config <patient>.json --collapse 40 [--frames 30]
python main_predict.py --gnn <model> --config <patient>.json --p0 300 --E 1300 [--set 'physics.gravity=...']
                                    # --model fast | fraction (default: the config's own; fraction: a surrogate trained on it)
```

### Prediction

`main_predict.py` is lung_collapse's prediction with the network as the forward model: `eurelaps_lung.predict.configure`
resolves the physics exactly as for the FEM (E from the collapse % by the rule, or p0 / E given; the CT values and
the compression limit; gravity and positions through `--set physics.gravity=...`), the geometry steps run when the
patient has no setup, and a collapse % is reached by `eurelaps_lung.fem.forward.find_q0` with a forward pass per step.
The outputs are the FEM's (`<output_dir>/runs/<run>/surface.vtp`, `state.npz`, `summary.json`, `sequence/` with the
Slicer loader; structures carried by the predicted displacement); `summary.json` adds `surrogate` (model, passes,
time) and `outside_training` (load outside the training ranges: the network extrapolates there). It only
predicts: how good the prediction is (against the FEM or against the real lungs) is `main_evaluate.py`'s. The mesh is made at the training lungs' size (`fem_setup.mesh_size_mm`, from the model's ranges). The model
file of `scripts/export_model.py` needs torch only (PhysicsNeMo's MeshGraphNet converted to `mgn_torch`, its Transolver to `transolver_torch`; not yet
GeoTransolver and GINO). It can be published: it opens with `torch.load(weights_only=True)` (no code can hide in it;
`main_predict.py` refuses any other model file) and holds no folders and no lung names; the export prints its sha256.

Every stage writes its folder with `config_used_<stage>.json`, `versions.json` and `logs/`. A training run goes to
`<output_dir>/<run_name>/` (both in the config; `--set run_name=...` for a variant), reading the FEM runs from
`<data.cache.dir>/<data.cache.generation>/` (shared by every run of that generation) and the lungs of `data.lungs`;
a `run_name` already used is refused unless `--resume`:

```
runs/<run_name>/  config_used_train.json  versions.json  split.json  frames.json  metrics.csv  data_seen.jsonl
                  logs/{train.log, generator_*.log}  checkpoints/{last,best}.pt
                  eval/ (scripts/eval_frames.py; eval/<name>/ main_evaluate.py)  export/ (scripts/export_model.py)
```

## Experiments

| Config | What |
|---|---|
| `train/exp1_data.json` | data loss only (PhysicsNeMo MeshGraphNet) |
| `train/exp1_data_torch.json` | the same with the plain torch MeshGraphNet |
| `train/exp1_admissible.json` | data + admissibility (penalty on J < φ + margin: the inverted tets; weight ramped up) |
| `train/exp2_data_phys.json` | data + physics residual (weight ramped up) |
| `train/exp2_relobralo.json` | the same with adaptive balancing (ReLoBRaLo) on top of the weights |
| `train/exp3_phys.json` | physics only: loads drawn on the fly, no FEM for training (`data.source: "loads"`) |
| `train/exp_mirror.json` | left ↔ right mirror ablation |
| `train/exp1_luna16.json`, `train/exp2_luna16.json` | experiments 1 and 2 on the IDC + LUNA16 lungs (`train/base_luna16.json`) |
| `train/exp_no_transolver_fast.json` | neural operators (`NEURAL_OPERATORS_PLAN.md`): Transolver in exp1_luna16's place, on exactly its runs and validation frames |
| `train/exp_no_geotransolver_fast.json`, `train/exp_no_geotransolver_fraction.json` | GeoTransolver (geometry and global context in every block) in the Transolver's place, 10 mm and 3.5 mm |
| `train/exp_no_gino_fast.json`, `train/exp_no_gino_fraction.json` | GINO (graph kernels to a regular latent grid, Fourier layers on it, and back to the nodes) in the Transolver's place, 10 mm and 3.5 mm; needs neuraloperator |
| `train/exp1_admissible_luna16.json` | data + admissibility on exp1_luna16's runs and frames |
| `train/exp_no_{transolver,geotransolver,gino}_fast_phys.json` | the physics-informed operators (PINO): exp2_luna16's loss (data + the FEM's residual); to run for the best operator |

All extend `train/base.json`: FEM runs from the cache `gen_v1`, 500 steps x 16 graphs x 100 epochs (~8 h on the
server's A100 MIG), validation every 5 epochs. The learning curve on the patients (GNN_PLAN.md 12.3) is
experiment 1 on nested subsets of the training patients, the validation unchanged:

```bash
for k in 10 20 40; do
  python main_train.py --config configs/train/exp1_data.json --set data.split.train_patients=$k run_name=exp1_lc$k
done                                # + exp1 itself (all the training patients)
```

Phase 2 (the fraction model: trees as a per-tet stiffness on the 3.5 mm mesh) uses `features.version` 2 (the
stiffness on nodes and edges) and the `*_fraction.json` datasets; its training configs come after the FEM
throughput test (NEXT.md).

`train/base.json` takes the IDC datasets only (`lungs/spie_aapm_*`, `nsclc_rg_*`, `anti_pd1_*`).
`train/base_luna16.json` adds `lungs/luna16_*` (runs in the same generation `gen_v1`) and keeps exp1_v1's
validation patients exactly (`data.split.val_from`: its `split.json`): every LUNA16 patient trains, and
`val.json` compares the runs with and without LUNA16 on the same frames. Its learning curve goes on with
`--config configs/train/exp1_luna16.json --set data.split.train_patients=$k run_name=exp1_luna16_lc$k`.

**Same data for every architecture**: the cache may grow between two trainings, so a comparison fixes the frame set.
`frames.json` in a run folder lists its runs (generation, lung, seed, frames, completion time; no FEM array) and
the validation frames it drew (`validate.max_samples`); the evaluations print its signature (comparable with the
results so far) and a fingerprint (generation and run times too: the same seeds solved again differ). Then
`data.cache.frames_from` trains another model on it. For a training from before this file:

```bash
python scripts/freeze_frames.py <runs>/exp1_luna16 --out <GNN>/frames/exp1_luna16.json   # says if the cache grew since
```

## Adding a model or a loss

One file with a registered class (`@MODELS.register("name")` with a `Params` dataclass and `core`, or
`@LOSSES.register("name")` with `__call__`), its import in `models/__init__.py` / `losses/__init__.py`, and a
config with `"type": "name"`. A loss balancer the same way (`@BALANCERS.register("name")` in
`losses/balance.py`, used as `"loss": {"balance": {"type": "name"}}`); an optimiser needs no code
(`"optim": {"type": "module:Class", "params": {...}}`). The contract tests (`tests/test_models.py`, `tests/test_losses.py`) loop over the
registries: a new component is tested without new test code. `"type": "module:Class"` works without registering.
A model on coordinates takes them from the batch in mm (`batch.geometry("pos", "vol", "origin", "box")`, relative to
the hilum), not from the normalised channels of `x`; one that wants dense (B, N, C) tensors goes through
`models/ragged.per_graph`.

## Tests

```bash
/opt/miniconda3/envs/lungfem/bin/python tests/test_<name>.py     # or pytest tests/
```

The real-lung tests use karl04 of the `lung_collapse` repository (`$LUNG_COLLAPSE`, default `../lung_collapse`;
its campaign-v3 folder and surfaces elsewhere: `$GNN_TEST_CASE`, `$GNN_TEST_DATA`; their FEM on the GPU:
`GNN_TEST_DEVICE=cuda`, fixtures in `tests/.tmp_cuda`; see `tests/helpers.py`),
prepared under two test ids, and its left lobes + CT as a public patient (`tests/test_prepare.py`); skipped
without it.
