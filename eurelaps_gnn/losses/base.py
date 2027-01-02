"""The loss interface (GNN_PLAN.md 15.3): a term maps (U, Batch) to (scalar, numbers to log). Context given
to every term: store (data.static.StaticStore of the main process), device, dtype."""

from dataclasses import dataclass


class LossTerm:
    @dataclass
    class Params:
        pass

    needs_target = True               # data terms; physics terms set False

    def __init__(self, params, store=None, device="cpu", dtype=None):
        self.params, self.store, self.device, self.dtype = params, store, device, dtype

    def residual_variant(self):
        """The (dtype, barrier_floor) of the CollapseResidual this term asks the store for; None: it asks none
        (the check of the residuals' RAM, data.static.residual_ram)."""
        return None

    def __call__(self, U, batch):
        raise NotImplementedError
