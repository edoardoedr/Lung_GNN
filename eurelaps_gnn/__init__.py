"""eurelaps_gnn: a graph neural network surrogate of the eurelaps_lung lung-collapse FEM.

Stages (one package each, a `main_*.py` per stage at the repository root):
    prepare    a lung (eurelaps_lung config) -> prepared lung folder (lung.json, static.npz, report)
    generate   prepared lungs -> FEM runs in the cache (random loads, forward solves only)
    data       cache + static graphs -> Sample -> Batch (features, normalisation, splits, samplers)
    models     Batch -> nodal displacement U (registry MODELS)
    losses     (U, Batch) -> scalar (registry LOSSES)
    metrics    (U, Batch) -> numbers (registry METRICS)
    training   the loop
"""

__version__ = "0.1.0"
