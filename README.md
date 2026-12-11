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

```bash
# the FEM (editable while both are developed) and this package, in the same environment
pip install -e <path>/lung_collapse[vtk,torch]
pip install -e .            # pins eurelaps-lung by git tag otherwise (pyproject.toml)
pip install nvidia-physicsnemo   # for the model "mgn_physicsnemo" (version to pin)
```

## Stages

```bash
# 1. prepare lungs (once): eurelaps_lung config -> lungs/<lung_id>/{lung.json, static.npz, prepare_report.json}
python main_prepare.py --config configs/datasets/cohort_v3.json            # the 16 patients, as test lungs

# 2. (optional) fill the cache without training; main_train.py with data.source "online" does it itself
python main_generate.py --config configs/generate.json --lungs '/home/jovyan/Dataset_Lungs/GNN/lungs/*' \
    --cache /home/jovyan/Dataset_Lungs/GNN/cache --generation gen_v1 --workers 4 --device cuda
python main_generate.py --config configs/generate.json --show <lung folder> 12     # a run's config + FEM command

# 3. train: one experiment = one config
python main_train.py --config configs/train/exp1_data.json
python main_train.py --config configs/train/exp2_data_phys.json --set loss.terms.1.weight=0.3 run_name=exp2_w03
python main_train.py --config configs/train/exp1_data.json --resume
```

Every stage writes its folder with `config_used_<stage>.json`, `versions.json` and `logs/`. A training run:

```
runs/<run_name>/  config_used_train.json  versions.json  split.json  metrics.csv  data_seen.jsonl
                  logs/{train.log, generator_*.log}  checkpoints/{last,best}.pt
```

## Experiments

| Config | What |
|---|---|
| `train/exp1_data.json` | data loss only (PhysicsNeMo MeshGraphNet) |
| `train/exp1_data_torch.json` | the same with the plain torch MeshGraphNet |
| `train/exp2_data_phys.json` | data + physics residual (weight ramped up) |
| `train/exp2_relobralo.json` | the same with adaptive balancing (ReLoBRaLo) on top of the weights |
| `train/exp3_phys.json` | physics only: loads drawn on the fly, no FEM for training (`data.source: "loads"`) |
| `train/exp_mirror.json` | left ↔ right mirror ablation |

## Adding a model or a loss

One file with a registered class (`@MODELS.register("name")` with a `Params` dataclass and `core`, or
`@LOSSES.register("name")` with `__call__`), its import in `models/__init__.py` / `losses/__init__.py`, and a
config with `"type": "name"`. A loss balancer the same way (`@BALANCERS.register("name")` in
`losses/balance.py`, used as `"loss": {"balance": {"type": "name"}}`); an optimiser needs no code
(`"optim": {"type": "module:Class", "params": {...}}`). The contract tests (`tests/test_models.py`, `tests/test_losses.py`) loop over the
registries: a new component is tested without new test code. `"type": "module:Class"` works without registering.

## Tests

```bash
/opt/miniconda3/envs/lungfem/bin/python tests/test_<name>.py     # or pytest tests/
```

The real-lung tests use karl04 of the `lung_collapse` repository (`$LUNG_COLLAPSE`, default `../lung_collapse`),
prepared under two test ids; skipped without it.
