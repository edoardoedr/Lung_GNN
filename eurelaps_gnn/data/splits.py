"""Train / validation split by patient (both lungs of a CT on the same side), stratified, or leave one dataset out
(GNN_PLAN.md 9). The meta of each lung comes from its prepare_report.json (no static load)."""

import json
from pathlib import Path

import numpy as np


def lung_meta(folders):
    """{lung_id: {patient_id, dataset, side, scanner, tags}}."""
    out = {}
    for lung_id, f in folders.items():
        r = json.loads((Path(f) / "prepare_report.json").read_text())
        out[lung_id] = dict(patient_id=r["patient_id"], dataset=r["dataset"], side=r["side"],
                            scanner=r.get("scanner"), tags=r.get("tags", []))
    return out


def split_lungs(meta, cfg, previous=None):
    """(train ids, val ids, record). cfg: config.SplitConfig. previous: the split.json named by cfg.val_from (read
    by the caller): its validation patients are the validation set, exactly (an error if one of them, or one of
    their lungs, is missing); every other patient, the new ones included, is a training patient."""
    patients = {}
    for lung_id, m in meta.items():
        patients.setdefault(m["patient_id"], []).append(lung_id)
    pdata = {p: dict(dataset=meta[ids[0]]["dataset"], sides=tuple(sorted(meta[i]["side"] for i in ids)))
             for p, ids in patients.items()}
    if cfg.val_from is not None:
        if previous is None:
            raise ValueError("split.val_from %s: the earlier split.json was not given" % cfg.val_from)
        val_p = {p for p, st in previous["patients"].items() if st == "val"}
        missing = sorted(val_p - set(patients))
        lost = sorted(L for L in previous["val"] if not any(_same_lung(i, L) for i in meta))
        if missing or lost:
            raise ValueError("split.val_from %s: validation patient(s) %s / lung(s) %s not among the lungs (data.lungs, "
                             "data.exclude): the validation set would differ" % (cfg.val_from, missing, lost))
    elif cfg.hold_out_dataset is not None:
        if cfg.hold_out_dataset not in {d["dataset"] for d in pdata.values()}:
            raise ValueError("split.hold_out_dataset %s: no lung of that dataset" % cfg.hold_out_dataset)
        val_p = {p for p, d in pdata.items() if d["dataset"] == cfg.hold_out_dataset}
    else:
        strata = {}
        for p in sorted(pdata):
            key = tuple(pdata[p][k] if k != "side" else pdata[p]["sides"] for k in cfg.stratify)
            strata.setdefault(key, []).append(p)
        rng = np.random.default_rng(cfg.seed)
        val_p = set()
        carry = 0.0                                   # rounding carried across strata: the total matches
        for key in sorted(strata, key=str):
            ps = list(strata[key])
            rng.shuffle(ps)
            want = cfg.val_fraction * len(ps) + carry
            k = int(round(want))
            if len(patients) > 1 and k >= len(ps) and len(strata) == 1:
                k = len(ps) - 1                       # keep at least one training patient
            carry = want - k
            val_p.update(ps[:k])
    train_p = training_order([p for p in sorted(patients) if p not in val_p], pdata, cfg.seed)
    used = train_p
    if cfg.train_patients is not None:
        if cfg.train_patients > len(train_p):
            raise ValueError("split.train_patients %d: only %d training patients" % (cfg.train_patients, len(train_p)))
        used = train_p[:cfg.train_patients]
    used_set = set(used)
    train = sorted(i for p in used for i in patients[p])
    val = sorted(i for p, ids in patients.items() if p in val_p for i in ids)
    status = lambda p: "val" if p in val_p else ("train" if p in used_set else "unused")
    if cfg.val_from is not None:
        extra = sorted(i for i in val if not any(_same_lung(i, L) for L in previous["val"]))
        if extra:
            raise ValueError("split.val_from %s: lungs %s of validation patients are not in its validation set" % (
                cfg.val_from, extra))
    record = dict(by="patient", hold_out_dataset=cfg.hold_out_dataset, val_from=cfg.val_from, seed=cfg.seed,
                  train_patients=cfg.train_patients, train_order=train_p,
                  patients={p: status(p) for p in sorted(patients)}, train=train, val=val)
    return train, val, record


def _same_lung(lung_id, earlier):
    """A lung of an earlier split: the same id, or that id with a variant appended (DatasetConfig.variant: the
    fraction lungs ..._<side>_g6 of the 10 mm lung ..._<side>, same patient_id)."""
    return lung_id == earlier or lung_id.startswith(earlier + "_")


def training_order(train_p, pdata, seed):
    """The training patients in a fixed order whose every prefix keeps the datasets' proportions (split.
    train_patients takes a prefix: the subsets of a learning curve are nested, and the validation set is the
    same for all of them). Shuffled within each dataset (seed), then interleaved: the next patient comes from the
    dataset furthest below its share."""
    by = {}
    for p in train_p:
        by.setdefault(pdata[p]["dataset"], []).append(p)
    rng = np.random.default_rng((seed, 1))
    for d in sorted(by):
        rng.shuffle(by[d])
    taken = {d: 0 for d in by}
    out = []
    while len(out) < len(train_p):
        d = min((d for d in sorted(by) if taken[d] < len(by[d])), key=lambda d: (taken[d] + 1) / len(by[d]))
        out.append(by[d][taken[d]])
        taken[d] += 1
    return out
