"""The paired statistics of the results (results/STATISTICS.md, written by scripts/results_tables.py): network against
network and network against the FEM, patient by patient. Plain Python.

- The unit is the patient: a patient's lungs (left / right, the tree variants g4 / g6 / g8) are averaged first, since
  they are not independent.
- Difference A - B on the patients both have (a network that does not reach the collapse % has no value there): mean, 95 %
  confidence interval (Student t), number of patients on which A is lower (every measure here: lower = better).
- p: Wilcoxon signed-rank test, two-sided, exact (every sign assignment of the ranks; mid-ranks for ties, zero
  differences dropped). p adj.: Holm's correction within a table's family of questions (network, loss, data, mesh); not
  for network against FEM, where "no difference" is the favourable answer.
"""

import math
import statistics as st

ALPHA = 0.05
FAMILIES = {"network": "Network", "loss": "Loss", "data": "Training data", "mesh": "Mesh"}


def t_cdf(t, df):
    """Student's t: P(T <= t), by Simpson's rule on the density."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    n = 2000
    h = abs(t) / n
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    s = f(0) + f(abs(t)) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    p = 0.5 + s * h / 3
    return p if t >= 0 else 1 - p


def t_quantile(p, df):
    lo, hi = 0.0, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def interval(d, _cache={}):
    """Mean of the differences and the half width of its 95 % confidence interval (None with fewer than 3)."""
    if len(d) < 3:
        return st.mean(d), None
    df = len(d) - 1
    if df not in _cache:
        _cache[df] = t_quantile(0.975, df)
    return st.mean(d), _cache[df] * st.stdev(d) / math.sqrt(len(d))


def wilcoxon(d):
    """Exact two-sided p of the signed-rank test (1.0 when every difference is 0)."""
    d = sorted((x for x in d if x != 0), key=abs)
    if not d:
        return 1.0
    ranks, i = [], 0                                          # doubled, so that mid-ranks stay integers
    while i < len(d):
        j = i
        while j < len(d) and math.isclose(abs(d[j]), abs(d[i]), rel_tol=1e-9):
            j += 1
        ranks += [i + 1 + j] * (j - i)
        i = j
    total = sum(ranks)
    ways = [1] + [0] * total                                  # ways[s]: sign assignments with positive-rank sum s
    for r in ranks:
        for s in range(total, r - 1, -1):
            ways[s] += ways[s - r]
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    return min(1.0, 2 * sum(ways[:min(w, total - w) + 1]) / 2 ** len(d))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, top = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out


def by_patient(per, metric):
    """{patient: mean over its lungs of the metric}; a lung without a value is left out."""
    out = {}
    for lung, v in per.items():
        if v.get(metric) is not None:
            out.setdefault(v.get("patient") or lung, []).append(v[metric])
    return {p: st.mean(x) for p, x in out.items()}


def paired(a, b):
    """The paired comparison of {patient: value} a and b; None without common patients."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = [a[p] - b[p] for p in common]
    m, h = interval(d)
    return dict(n=len(d), a=st.mean(a[p] for p in common), b=st.mean(b[p] for p in common), diff=m, half=h,
                better=sum(x < 0 for x in d), p=wilcoxon(d))


def diff_cell(c):
    if c is None:
        return ""
    return "%+.2f" % c["diff"] + ("" if c["half"] is None else " [%+.2f, %+.2f]" % (c["diff"] - c["half"], c["diff"] + c["half"]))


def p_cell(p):
    return "< 0.001" if p < 0.001 else "%.3f" % p


def verdict(c):
    if c["adj"] >= ALPHA:
        return "no difference shown"
    return "**A better**" if c["diff"] < 0 else "**A worse**"


def table(rows, head, ref_name, adjusted=True):
    """rows: (label cells, comparison, comparison on the reference patients)."""
    out = ["| %s | Patients | A [mm] | B [mm] | A − B [95 %% CI] | A better on | p |%s Reading |%s" % (
        " | ".join(head), " p adj. |" if adjusted else "", " %s: A − B |" % ref_name if ref_name else "")]
    out.append("|" + "---|" * (len(head) + 7 + adjusted + bool(ref_name)))
    for cells, c, cr in rows:
        out.append("| %s | %d | %.2f | %.2f | %s | %d/%d | %s |%s %s |%s" % (
            " | ".join(cells), c["n"], c["a"], c["b"], diff_cell(c), c["better"], c["n"], p_cell(c["p"]),
            " %s |" % p_cell(c["adj"]) if adjusted else "", verdict(c), " %s |" % diff_cell(cr) if ref_name else ""))
    return out


# (title, evaluation kind, metric, has the reference patients)
MEASURES = (("Validation, |GNN − FEM| points (nodal error)", "val", "points", False),
            ("Validation, |GNN − FEM| ASSD", "val", "assd", False),
            ("Cohort, |GNN − FEM| points (nodal error)", "fem", "points", True),
            ("Cohort, |GNN − FEM| ASSD", "fem", "assd", True),
            ("Cohort, ASSD to the real lung, forward with the rule (leave-one-out E)", "real", "gnn", True),
            ("Cohort, ASSD to the real lung, at the fitted loads (fit)", "fit", "gnn", True))


def network_section(cfg, data, info):
    ref = set(cfg["reference_lungs"])
    out, waiting = [], []
    for title, kind, metric, has_ref in MEASURES:
        rows, notes = [], []
        for q in cfg.get("comparisons", []):
            if kind not in q.get("kinds", ("val", "fem", "real", "fit")):
                continue
            a, b = q["a"], q["b"]
            pa, pb = data.get((a, kind)), data.get((b, kind))
            if not pa or not pb:
                waiting.append((a if not pa else b, kind))
                continue
            sa, sb = (info.get((x, kind), {}) for x in (a, b))
            if kind in ("val", "fem") and any(sa.get(k) and sb.get(k) and sa[k] != sb[k]
                                              for k in ("frames", "frames_signature")):
                notes.append("%s and %s: not compared, evaluated on different frames." % (a, b))
                continue
            c = paired(by_patient(pa, metric), by_patient(pb, metric))
            if c is None:
                continue
            sub = lambda per: {l: v for l, v in per.items() if l in ref}
            rows.append((q, c, paired(by_patient(sub(pa), metric), by_patient(sub(pb), metric)) if has_ref else None))
        if not rows and not notes:
            continue
        for fam in FAMILIES:
            cs = [c for q, c, _ in rows if q["family"] == fam]
            for c, adj in zip(cs, holm([c["p"] for c in cs])):
                c["adj"] = adj
        out += ["### %s" % title, ""]
        if rows:
            rows.sort(key=lambda t: list(FAMILIES).index(t[0]["family"]))
            out += table([((FAMILIES[q["family"]], q["question"], q["a"], q["b"]), c, cr) for q, c, cr in rows],
                         ("Family", "Question", "A", "B"), "the %d reference" % len(ref) if has_ref else "")
        out += [""] + ["- " + n for n in notes] + ([""] if notes else [])
    return out, sorted(set(waiting))


def fem_section(cfg, data):
    ref, out = set(cfg["reference_lungs"]), []
    for title, kind in (("Forward with the rule (leave-one-out E, the real collapse %)", "real"),
                        ("At the fitted loads (fit)", "fit")):
        rows = []
        for m in cfg["runs"]:
            per = data.get((m["run"], kind))
            if not per:
                continue
            both = {l: v for l, v in per.items() if v["gnn"] is not None and v["fem"] is not None}
            c = paired(by_patient(both, "gnn"), by_patient(both, "fem"))
            if c is None:
                continue
            sub = {l: v for l, v in both.items() if l in ref}
            missed = len(per) - len(both)
            rows.append(((m["run"], m.get("net", cfg.get("default_net", "")), "%d" % missed), c,
                         paired(by_patient(sub, "gnn"), by_patient(sub, "fem"))))
        if rows:
            for _, c, _ in rows:
                c["adj"] = c["p"]
            out += ["### %s" % title, ""]
            out += table(rows, ("A = network", "Network", "No result on"), "the %d reference" % len(ref), False) + [""]
    return out


def quality_section(cfg, data, info):
    out = []
    for title, kind in (("Validation", "val"), ("Cohort", "fem")):
        rows = []
        for m in cfg["runs"]:
            c = info.get((m["run"], kind))
            if not c:
                continue
            g = lambda k, f="%.2f": f % c[k] if c.get(k) is not None else ""
            share = "%.0f %%" % (100 * c["frames_with_inverted_tets"] / c["frames"]) \
                if c.get("frames") and c.get("frames_with_inverted_tets") is not None else ""
            rows.append("| %s |" % " | ".join([m["run"], m.get("net", cfg.get("default_net", "")), g("frames", "%d"),
                                               g("err_mean"), g("err_p95"), g("collapse_percent_error_abs_mean"), share,
                                               g("admissibility_tets_inverted_mean"),
                                               g("admissibility_tets_below_phi_mean", "%.1f")]))
        if rows:
            out += ["### %s" % title, "", "| Model | Network | Frames | \\|GNN − FEM\\| mean | p95 | Collapse % error "
                    "| Frames with inverted tets | Inverted tets / frame | Tets < φ / frame |", "|" + "---|" * 9] + rows + [""]
    return out


def cost_section(cfg, data, train):
    rows = []
    for m in cfg["runs"]:
        t = train.get(m["run"], {})
        secs = [v["seconds"] for v in data.get((m["run"], "fit"), {}).values() if v.get("seconds") is not None]
        search = [v["seconds"] for v in data.get((m["run"], "real"), {}).values() if v.get("seconds") is not None]
        g = lambda k, f: f % t[k] if t.get(k) is not None else ""
        me, ep = t.get("minutes_per_epoch"), t.get("epochs")
        rows.append("| %s |" % " | ".join([
            m["run"], m.get("net", cfg.get("default_net", "")), "%.2f M" % (t["parameters"] / 1e6) if t.get("parameters") else "",
            g("minutes_per_epoch", "%.1f"), "%.1f" % (me * ep / 60) if me and ep else "", g("gpu_peak_gb", "%.1f"),
            "%.1f" % st.median(secs) if secs else "", "%.1f" % st.median(search) if search else ""]))
    return ["| Model | Network | Parameters | Training, min / epoch | Training, hours | Peak GPU, GB | Prediction, s "
            "| Prediction + load search, s |", "|" + "---|" * 8] + rows + [""]


def document(cfg, data, info, train):
    nets, waiting = network_section(cfg, data, info)
    names = dict(val="validation", fem="cohort vs FEM", real="cohort vs real", fit="cohort vs real, fitted loads")
    out = ["# Statistics", "",
           "Generated by `scripts/results_tables.py` (`scripts/results_stats.py`) from the CSVs of `results/runs.json`: do "
           "not edit by hand. The questions are its `comparisons`.", "",
           "How to read: [mm], lower is better. A and B are means over the **patients** both have (a patient's lungs "
           "averaged first), so they can differ from the final table (means over lungs). \"A − B\" below 0: A is better. "
           "p: exact Wilcoxon signed-rank test; p adj.: Holm's correction within the family. \"No difference shown\" "
           "(p adj. ≥ %g) is not \"equal\": look at the interval. One training per network: the tests cover the patients' "
           "variability, not the training's (seeds). The validation patients also chose each run's best epoch." % ALPHA, "",
           "## 1. Network against network", ""] + nets
    out += ["## 2. Against the real lungs: network − FEM", "",
            "A = the network's ASSD to the real collapsed lung, B = the ASSD of the FEM it replaces, on the same patients. "
            "\"No result on\": patients the network did not predict (collapse % not reached, or no FEM run to take E from). "
            "p is not corrected for the number of networks: here the hoped-for answer is \"no difference\", and a "
            "correction would hide a network that is worse than the FEM.", ""]
    out += fem_section(cfg, data)
    out += ["## 3. Mesh quality and secondary errors", "", "Means over the frames.", ""] + quality_section(cfg, data, info)
    out += ["## 4. Cost", "", "Training on the server's A100, validation excluded, sometimes beside other jobs (median epoch x "
            "epochs); prediction: median seconds per patient of the evaluations "
            "against the real lungs (writing the files included).", ""] + cost_section(cfg, data, train)
    if waiting:
        runs = {}
        for run, kind in waiting:
            runs.setdefault(run, []).append(names[kind])
        out += ["## 5. Waiting for results", "", "Runs of the planned comparisons without an evaluation yet:", ""]
        out += ["- %s: %s" % (r, ", ".join(k)) for r, k in runs.items()] + [""]
    return "\n".join(out)
