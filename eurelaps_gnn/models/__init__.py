"""models: Batch -> U (registry MODELS). A new model = one file with a registered class + its import here
(GNN_PLAN.md 15.4)."""

from . import geotransolver, gino, mgn, mgn_torch, transolver, transolver_torch  # noqa: F401  (registration)
from .base import SurrogateModel, build_model, load_model  # noqa: F401
