"""The training loop (GNN_PLAN.md 5b.2, 9): data (online generation + cache), model, composite loss, metrics,
validation on the fixed set, checkpoints, metrics.csv."""

import csv
import json
import logging
import math
import time

import numpy as np
import torch

from ..data import build_data
from ..data.static import residual_ram
from ..losses import CompositeLoss
from ..models import build_model
from ..registry import METRICS
from ..runner import memory_limit
from . import checkpoint, optim

log = logging.getLogger(__name__)
DTYPES = dict(float32=torch.float32, float64=torch.float64)


def resolve_device(name):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def aggregate(values):
    """{metric: {name: [per graph]}} -> flat {metric_name_mean / _p95 / _max}."""
    out = {}
    for m, d in values.items():
        for k, v in d.items():
            a = np.asarray(v, float)
            if a.size == 0:
                continue
            out["%s_%s_mean" % (m, k)] = float(np.nanmean(a))
            out["%s_%s_p95" % (m, k)] = float(np.nanpercentile(a, 95))
            out["%s_%s_max" % (m, k)] = float(np.nanmax(a))
    return out


def evaluate(model, loader, metrics, loss_fn, device, dtype):
    """Metrics and loss over a loader (no gradients through the model)."""
    model.eval()
    vals, losses = {}, []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, dtype)
            U = model(batch)
            for name, m in metrics.items():
                if m.needs_target and batch.y is None:
                    continue
                for k, v in m(U, batch).items():
                    vals.setdefault(name, {}).setdefault(k, []).extend(v)
            if loss_fn is not None:
                try:
                    losses.append(loss_fn(U, batch)[1]["total"])
                except ValueError:
                    pass
    out = aggregate(vals)
    if losses:
        out["loss"] = float(np.mean(losses))
    # the plan's names: "nodal_error_mean" = the mean over graphs of the per-graph mean error
    if "nodal_error_mean_mean" in out:
        out["nodal_error_mean"] = out["nodal_error_mean_mean"]
    return out


class CSVLog:
    def __init__(self, path):
        self.path, self.keys = path, None

    def write(self, row):
        if self.keys is None:
            self.keys = list(row)
            if self.path.is_file():
                with open(self.path) as f:
                    first = f.readline().strip()
                self.keys = first.split(",") if first else self.keys
            else:
                with open(self.path, "w", newline="") as f:
                    csv.writer(f).writerow(self.keys)
        new = [k for k in row if k not in self.keys]
        if new:                                         # a new column (e.g. validation appears later): rewrite
            rows = list(csv.DictReader(open(self.path))) if self.path.is_file() else []
            self.keys += new
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, self.keys)
                w.writeheader()
                w.writerows(rows)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.keys).writerow(row)


def check_residual_ram(cfg, data, loss_fn, val_loss, metrics, device, limit=None):
    """Refuse a training whose physics residuals would take more than data.residual_ram_fraction of the RAM
    (runner.memory_limit: the container's). 2027-01-02: exp1_admissible_fraction, residual_cache null, kept every
    one of ~5500 3.5 mm residuals; its process grew to 105 GB and the container was restarted at its 128 GB limit,
    twice, every job on the server with it. Returns the estimate (None: no residual in RAM, or no check)."""
    frac = cfg.data.residual_ram_fraction
    if frac is None:
        return None
    limit = limit or memory_limit()
    if limit is None:
        log.warning("residual RAM: the memory limit is unknown, not checked")
        return None
    mirror = cfg.data.augment.mirror
    train = [(l, m) for l in data.split["train"] for m in ((False, True) if mirror else (False,))]
    val = [(l, False) for l in data.split["val"]] if data.val_loader is not None else []
    tv = [t.residual_variant() for _, t, _ in loss_fn.terms]
    vv = ([t.residual_variant() for _, t, _ in val_loss.terms] if val_loss is not None else []) + \
         [m.residual_variant() for m in metrics.values()]
    est = residual_ram(data.store, train, val, tv, vv, device)
    if est is None:
        return None
    gb = 2 ** 30
    log.info("residual RAM: %d residuals of up to %.0f MB, %d kept (data.residual_cache %s): %.1f GB of %.0f GB",
             est["entries"], est["bytes_each"] / 2 ** 20, est["kept"], est["cap"], est["total"] / gb, limit / gb)
    if est["total"] > frac * limit:
        fit = int(frac * limit // max(est["bytes_each"], 1))
        raise ValueError(
            "residual RAM: %d residuals x %.0f MB = %.1f GB kept in RAM, more than data.residual_ram_fraction %.2f of "
            "the %.0f GB this process may use (past the limit the container is killed, every job with it): set "
            "data.residual_cache <= %d (an LRU: a residual dropped is rebuilt when needed)"
            % (est["kept"], est["bytes_each"] / 2 ** 20, est["total"] / gb, frac, limit / gb, fit))
    return est


def run(cfg, run_dir, resume=False):
    """cfg: config.TrainConfig. Returns the best validation value (or the last training loss)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device, dtype = resolve_device(cfg.device), DTYPES[cfg.dtype]
    if device.type == "mps" and dtype == torch.float64:
        raise ValueError("dtype float64 is not available on mps")
    ckpt_dir = run_dir / "checkpoints"
    state = checkpoint.load(ckpt_dir / "last.pt") if resume and (ckpt_dir / "last.pt").is_file() else None
    if resume and state is None:
        log.warning("--resume: no checkpoint in %s, starting from scratch", ckpt_dir)
    data = build_data(cfg, run_dir, checkpoint.normaliser_state(state) if state else None)
    try:
        model = build_model(cfg.model, data.spec, data.normaliser).to(device, dtype)
        if state is not None:
            model.load_state_dict(state["model_state"])
        n_par = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
        log.info("model %s: %d parameters, device %s, %s", cfg.model.get("type"), n_par, device, cfg.dtype)
        ctx = dict(store=data.store, device=device, dtype=dtype)
        loss_fn = CompositeLoss(cfg.loss, cfg.data.source != "loads", seed=cfg.seed, **ctx)
        val_loss = CompositeLoss(cfg.loss, True, balance=False, **ctx) if data.val_loader is not None else None
        metrics = {m: METRICS.build(m if isinstance(m, dict) else {"type": m}, **ctx) for m in cfg.validate.metrics}
        check_residual_ram(cfg, data, loss_fn, val_loss, metrics, device)
        opt, sched = optim.build(model, cfg.optim)
        start, best = 0, math.inf
        if state is not None:
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            loss_fn.load_state_dict(state.get("loss_state"))
            checkpoint.set_rng_state(state.get("rng"))
            start, best = state["epoch"] + 1, state["best"]
        csvlog = CSVLog(run_dir / "metrics.csv")
        for epoch in range(start, cfg.optim.epochs):
            t0 = time.time()
            new_runs = data.set_epoch(epoch)
            loss_fn.set_epoch(epoch)
            if val_loss is not None:
                val_loss.set_epoch(epoch)
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            sums, n = {}, 0
            for batch in data.train_loader:
                batch = batch.to(device, dtype)
                U = model(batch)
                loss, logs = loss_fn(U, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss at epoch %d: %s" % (epoch, logs))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                # the norm before clipping is logged (a clip of inf only measures it)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.clip or math.inf)
                if not torch.isfinite(gnorm):
                    raise FloatingPointError("non-finite gradient at epoch %d: %s" % (epoch, logs))
                logs["grad_norm"] = float(gnorm)
                opt.step()
                for k, v in logs.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                n += 1
            sched.step()
            row = dict(epoch=epoch, time_s=round(time.time() - t0, 2), lr=opt.param_groups[0]["lr"], new_runs=new_runs)
            row.update({"train/%s" % k: v / max(n, 1) for k, v in sums.items()})
            row["step_s"] = round((time.time() - t0) / max(n, 1), 4)          # the training steps only, data included
            if device.type == "cuda":
                row.update(gpu_peak_gb=round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2),
                           gpu_reserved_gb=round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2))
            if data.cache is not None:
                c = data.counts()
                row.update(cache_runs=sum(v["ok"] + v["failed"] for v in c.values()),
                           cache_frames=sum(v["frames"] for v in c.values()))
                with open(run_dir / "data_seen.jsonl", "a") as f:
                    f.write(json.dumps(dict(epoch=epoch, runs={k: v["ok"] + v["failed"] for k, v in c.items()})) + "\n")
            # best.pt: by checkpoint.best_by on the epochs that validate; by the training loss only without a
            # validation set (an epoch without validation never competes: with validate.every_epochs > 1 a training
            # loss against a validation error in mm would pick the best by the wrong number, 2026-12-14)
            score = row.get("train/total", math.inf) if data.val_loader is None else None
            if data.val_loader is not None and (epoch + 1) % cfg.validate.every_epochs == 0:
                v = evaluate(model, data.val_loader, metrics, val_loss, device, dtype)
                row.update({"val/%s" % k: x for k, x in v.items()})
                if cfg.checkpoint.best_by not in row:
                    raise ValueError("checkpoint.best_by %s: not among the validation values (%s)"
                                     % (cfg.checkpoint.best_by, ", ".join(k for k in row if k.startswith("val/"))))
                score = row[cfg.checkpoint.best_by]
            csvlog.write(row)
            log.info("epoch %d: %s", epoch, ", ".join("%s %.4g" % (k, v) for k, v in row.items()
                                                       if isinstance(v, float) and (k.startswith("train/total")
                                                                                    or k.startswith("val/nodal_error_mean")
                                                                                    or k == "val/loss")))
            improved = score is not None and score < best
            if improved:
                best = score
            if "last" in cfg.checkpoint.keep:
                checkpoint.save(ckpt_dir / "last.pt", model, opt, sched, epoch, best, loss_state=loss_fn.state_dict())
            if improved and "best" in cfg.checkpoint.keep:
                checkpoint.save(ckpt_dir / "best.pt", model, opt, sched, epoch, best, dict(score=score),
                                loss_state=loss_fn.state_dict())
        return best
    finally:
        data.close()
