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


def split_lungs(meta, cfg):
    """(train ids, val ids, record). cfg: config.SplitConfig."""
    patients = {}
    for lung_id, m in meta.items():
        patients.setdefault(m["patient_id"], []).append(lung_id)
    pdata = {p: dict(dataset=meta[ids[0]]["dataset"], sides=tuple(sorted(meta[i]["side"] for i in ids)))
             for p, ids in patients.items()}
    if cfg.hold_out_dataset is not None:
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
    train = sorted(i for p, ids in patients.items() if p not in val_p for i in ids)
    val = sorted(i for p, ids in patients.items() if p in val_p for i in ids)
    record = dict(by="patient", hold_out_dataset=cfg.hold_out_dataset, seed=cfg.seed,
                  patients={p: ("val" if p in val_p else "train") for p in sorted(patients)},
                  train=train, val=val)
    return train, val, record
