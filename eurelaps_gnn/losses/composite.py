"""The total loss: a list of weighted terms from the config, each weight a number or a schedule
(GNN_PLAN.md 7, 15.3):

    {"type": "physics_residual", "weight": 0.1, "params": {...}}
    "weight": {"schedule": "linear", "from": 0.0, "to": 0.1, "epochs": [0, 20]}
    "weight": {"schedule": "step", "epochs": [0, 10, 50], "values": [0.0, 0.01, 0.1]}

and an optional adaptive balancer on top of the weights (losses/balance.py):

    "loss": {"terms": [...], "balance": {"type": "relobralo" | "softadapt", "params": {...}}}

total = sum_i w_i(epoch) * lambda_i * L_i; lambda only in training (the validation loss is the plain weighted
sum, comparable across epochs).
"""

import torch

from ..registry import BALANCERS, LOSSES
from .balance import check_finite


def weight_at(w, epoch):
    if isinstance(w, (int, float)):
        return float(w)
    s = w.get("schedule")
    if s == "linear":
        e0, e1 = w["epochs"]
        t = min(max((epoch - e0) / max(e1 - e0, 1), 0.0), 1.0)
        return float(w["from"] + t * (w["to"] - w["from"]))
    if s == "step":
        v = w["values"][0]
        for e, x in zip(w["epochs"], w["values"]):
            if epoch >= e:
                v = x
        return float(v)
    raise ValueError("loss weight: a number or {\"schedule\": \"linear\" | \"step\", ...}")


class CompositeLoss:
    """balance: False = ignore loss.balance (the validation loss). seed: the balancer's random lookback."""

    def __init__(self, loss_cfg, has_targets, balance=True, seed=0, **context):
        terms = loss_cfg.get("terms") if isinstance(loss_cfg, dict) else None
        if not terms:
            raise ValueError("loss: {\"terms\": [{\"type\": ..., \"weight\": ..., \"params\": {...}}, ...]}")
        unknown = {k for k in loss_cfg if not k.startswith("_")} - {"terms", "balance"}
        if unknown:
            raise ValueError("loss: unknown keys %s (terms, balance)" % sorted(unknown))
        b = loss_cfg.get("balance")
        self.balancer = BALANCERS.build(b, seed=seed) if b else None   # built (checked) even if not used
        if not balance:
            self.balancer = None
        self.terms = []
        for i, t in enumerate(terms):
            term = LOSSES.build(t, **context)
            if term.needs_target and not has_targets:
                raise ValueError("loss term %d (%s) needs FEM targets: data.source \"loads\" has none" % (i, t["type"]))
            w = t.get("weight", 1.0)
            weight_at(w, 0)                                     # checked now
            self.terms.append(("%s" % t["type"] if [x["type"] for x in terms].count(t["type"]) == 1
                               else "%s_%d" % (t["type"], i), term, w))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def state_dict(self):
        return dict(balancer=self.balancer.state_dict() if self.balancer is not None else None)

    def load_state_dict(self, s):
        if self.balancer is not None and s and s.get("balancer") is not None:
            self.balancer.load_state_dict(s["balancer"])

    def __call__(self, U, batch):
        """One call = one step of the balancer: call it once per training batch."""
        vals, logs = [], {}
        for name, term, w in self.terms:
            wv = weight_at(w, self.epoch)
            if wv == 0.0:
                continue
            v, extra = term(U, batch)
            vals.append((name, wv, v))
            logs[name] = float(v.detach())
            logs.update({"%s/%s" % (name, k): x for k, x in extra.items()})
        if not vals:
            raise ValueError("every loss weight is 0 at epoch %d" % self.epoch)
        lam = (check_finite(self.balancer({n: logs[n] for n, _, _ in vals})) if self.balancer is not None
               else {n: 1.0 for n, _, _ in vals})
        total = 0.0
        for name, wv, v in vals:
            total = total + (wv * lam[name]) * v
            if self.balancer is not None:
                logs["lambda/%s" % name] = lam[name]
        logs["total"] = float(total.detach())
        return total, logs
