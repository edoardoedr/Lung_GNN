"""Adaptive loss balancing (registry BALANCERS): multipliers lambda_i of the loss terms, recomputed at every
training step from the terms' values alone (no extra backward pass). Rewritten from the meta-losses of
PhysicsNeMo-Sym (`physicsnemo.sym.loss.aggregator`: Relobralo, SoftAdapt), same update rules and defaults,
so they run and are tested without PhysicsNeMo.

    "loss": {"terms": [...], "balance": {"type": "relobralo", "params": {"alpha": 0.95}}}

How they combine with the configured weights (losses/composite.py): total = sum_i w_i(epoch) * lambda_i * L_i.
The balancer sees the raw L_i (so a weight schedule does not look like a change of the loss); w_i = 0 still
switches a term off, and a term that switches on gets lambda 1 at its first step. lambda is not differentiated.
The multipliers sum to the number of active terms (they redistribute, they do not rescale the total).

Steps where a term is non-finite or <= 0 (e.g. physics_residual with every graph of the batch skipped) leave the
state unchanged and reuse the last multipliers: a ratio to 0 would blow the softmax up.

References: Bischof & Kraus, "Multi-objective loss balancing for physics-informed deep learning" (2021,
ReLoBRaLo); Heydari, Thompson & Mehmood, "SoftAdapt" (2019).
"""

import math
from dataclasses import dataclass

import numpy as np

from ..registry import BALANCERS


def _softmax_times_m(z):
    """m * softmax(z): sums to m = len(z)."""
    z = np.asarray(z, float)
    e = np.exp(z - z.max())
    return len(z) * e / e.sum()


class LossBalancer:
    @dataclass
    class Params:
        pass

    def __init__(self, params, seed=0):
        self.params, self.seed = params, seed
        self.lam = {}                   # name -> current multiplier
        self.steps = 0

    def __call__(self, values):
        """values: {name: float} of the active terms -> {name: lambda}. One call = one training step."""
        names = list(values)
        v = np.array([values[k] for k in names], float)
        new = [k for k in names if k not in self.lam]
        for k in new:
            self.lam[k] = 1.0
        ok = bool(np.all(np.isfinite(v)) and np.all(v > 0))
        if ok and len(names) > 1 and not new and self._ready(names):
            self._update(names, v)
        if ok:
            self._record(names, v)
        self.steps += 1
        return {k: self.lam[k] for k in names}

    def _ready(self, names):
        return True

    def _update(self, names, v):
        raise NotImplementedError

    def _record(self, names, v):
        raise NotImplementedError

    def state_dict(self):
        return dict(lam=dict(self.lam), steps=self.steps)

    def load_state_dict(self, s):
        self.lam, self.steps = dict(s["lam"]), int(s["steps"])


@BALANCERS.register("relobralo")
class ReLoBRaLo(LossBalancer):
    """Relative Loss Balancing with Random Lookback:
        bal(t, t')  = m * softmax_i( L_i(t) / (T * L_i(t') + eps) )
        lam(t)      = alpha * [rho * lam(t-1) + (1 - rho) * bal(t, 0)] + (1 - alpha) * bal(t, t-1),
        rho ~ Bernoulli(rho_mean)
    t = 0 is the term's first finite, positive value. A term that falls fast relative to the others gets less
    weight. Defaults = PhysicsNeMo-Sym's (alpha 0.95, beta = rho_mean 0.99, tau = temperature 1); the paper's
    are alpha 0.999, rho_mean 0.999, temperature 0.1."""

    @dataclass
    class Params:
        alpha: float = 0.95             # weight of the history (vs the last step)
        rho_mean: float = 0.99          # expected rho: 1 - rho_mean = chance of looking back to t = 0
        temperature: float = 1.0
        eps: float = 1e-8

    def __init__(self, params, seed=0):
        super().__init__(params, seed)
        if not (0 <= params.alpha <= 1 and 0 <= params.rho_mean <= 1 and params.temperature > 0):
            raise ValueError("relobralo: alpha, rho_mean in [0, 1], temperature > 0")
        self.rng = np.random.default_rng(seed)
        self.init, self.prev = {}, {}

    def _ready(self, names):
        return all(k in self.prev for k in names)

    def _update(self, names, v):
        p = self.params
        T, eps = p.temperature, p.eps
        init = np.array([self.init[k] for k in names])
        prev = np.array([self.prev[k] for k in names])
        lam = np.array([self.lam[k] for k in names])
        bal_init = _softmax_times_m(v / (T * init + eps))
        bal_prev = _softmax_times_m(v / (T * prev + eps))
        rho = float(self.rng.random() < p.rho_mean)
        lam = p.alpha * (rho * lam + (1 - rho) * bal_init) + (1 - p.alpha) * bal_prev
        self.lam.update(zip(names, lam.tolist()))

    def _record(self, names, v):
        for k, x in zip(names, v.tolist()):
            self.init.setdefault(k, x)
            self.prev[k] = x

    def state_dict(self):
        return dict(super().state_dict(), init=dict(self.init), prev=dict(self.prev),
                    rng=self.rng.bit_generator.state)

    def load_state_dict(self, s):
        super().load_state_dict(s)
        self.init, self.prev = dict(s["init"]), dict(s["prev"])
        self.rng.bit_generator.state = s["rng"]


@BALANCERS.register("softadapt")
class SoftAdapt(LossBalancer):
    """SoftAdapt with relative rates of change (PhysicsNeMo-Sym's form):
        lam(t) = m * softmax_i( beta * L_i(t) / (L_i(t-1) + eps) )
    a term that decreases slower than the others gets more weight. beta 1 = PhysicsNeMo-Sym. The ratio of two
    consecutive batches is noisy: `smoothing` s > 0 compares exponential moving averages of the values instead
    (L_ema = s * L_ema + (1 - s) * L), 0 = PhysicsNeMo-Sym."""

    @dataclass
    class Params:
        beta: float = 1.0
        smoothing: float = 0.0
        eps: float = 1e-8

    def __init__(self, params, seed=0):
        super().__init__(params, seed)
        if not (0 <= params.smoothing < 1):
            raise ValueError("softadapt: smoothing in [0, 1)")
        self.prev, self.ema = {}, {}

    def _ready(self, names):
        return all(k in self.prev for k in names)

    def _smoothed(self, names, v):
        s = self.params.smoothing
        return np.array([s * self.ema[k] + (1 - s) * x if k in self.ema else x for k, x in zip(names, v.tolist())])

    def _update(self, names, v):
        cur = self._smoothed(names, v)
        prev = np.array([self.prev[k] for k in names])
        lam = _softmax_times_m(self.params.beta * cur / (prev + self.params.eps))
        self.lam.update(zip(names, lam.tolist()))

    def _record(self, names, v):
        cur = self._smoothed(names, v)
        for k, x in zip(names, cur.tolist()):
            self.ema[k] = x
            self.prev[k] = x

    def state_dict(self):
        return dict(super().state_dict(), prev=dict(self.prev), ema=dict(self.ema))

    def load_state_dict(self, s):
        super().load_state_dict(s)
        self.prev, self.ema = dict(s["prev"]), dict(s["ema"])


def check_finite(lam):
    if not all(math.isfinite(x) for x in lam.values()):
        raise FloatingPointError("loss balancer: non-finite multipliers %s" % lam)
    return lam
