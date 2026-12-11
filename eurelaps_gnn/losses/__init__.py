"""losses: (U, Batch) -> scalar (registry LOSSES). Not from PhysicsNeMo: the data term is a few lines of torch,
the physics terms need the FEM's own residual (GNN_PLAN.md 15.3). The balancers (`balance.py`, registry
BALANCERS) are rewritten from PhysicsNeMo-Sym's meta-losses."""

from . import balance, data, physics  # noqa: F401  (registration)
from .base import LossTerm  # noqa: F401
from .composite import CompositeLoss, weight_at  # noqa: F401
