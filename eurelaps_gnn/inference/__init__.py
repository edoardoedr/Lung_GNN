"""inference: a trained surrogate as a forward model (GNN_PLAN.md 10). What a prediction needs and nothing of the
training (no cache, no losses, no optimiser):

    surrogate.py   Surrogate: a model from a training run, a checkpoint or an exported model file; the static graph
                   of a lung built in memory from its eurelaps_lung setup; displacements for a list of loads; the
                   training ranges and the checks of a load against them
    predict.py     run(): eurelaps_lung.predict's prediction (same arguments, same physics resolution, same
                   output files) with the surrogate in place of the FEM; the q0 search is eurelaps_lung's find_q0
    export.py      export(): a run's checkpoint -> one self-contained model file (plain torch weights, the feature
                   spec, the normaliser, the training ranges): what 3D Slicer loads
"""
