#!/usr/bin/env python
"""Predict the collapsed lung of one patient with the trained surrogate (GNN_PLAN.md 10): eurelaps_lung's
main_predict.py (lung_collapse) with the network in place of the FEM. Same arguments, same physics (E from the
collapse % by the rule, or p0 / E given; the CT values and the compression limit; gravity), same output files
(output_dir/runs/<run>/: surface.vtp, state.npz, summary.json, and with --frames the sequence/ for 3D Slicer).

    python main_predict.py --gnn MODEL --config PATIENT.json --collapse 40 [--frames 30]
    python main_predict.py --gnn MODEL --config PATIENT.json --collapse target      # the collapse % of inputs.collapsed
    python main_predict.py --gnn MODEL --config PATIENT.json --p0 330 [--E 1300]
    python main_predict.py --gnn MODEL --config PATIENT.json --collapse 40 \\
        --set 'physics.gravity={"reference": "supine", "collapse": "left_lateral"}'

MODEL: an exported model file (scripts/export_model.py: plain torch, the training ranges inside: what 3D Slicer
uses), a training run folder (its checkpoints/<--checkpoint>.pt) or a checkpoint file. PATIENT.json: an
eurelaps_lung config (inputs.inflated, the hilum structures, the CT or --ct-density / --emphysema); the model
geometry (geometry -> hilum -> fem_setup) is built first when its problem.npz is missing. With --collapse the q0 is
searched with the network (eurelaps_lung's find_q0, each step a forward pass). A load outside the training data is
reported (log and summary["outside_training"]): the network extrapolates there. Only the prediction: how good it is,
against the FEM or against the real collapsed lungs, is main_evaluate.py's.
"""

import argparse
import sys

from eurelaps_gnn.runner import available_cpus, set_threads

STRUCTURES = ("tumour", "airways", "arteries", "veins")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gnn", required=True, metavar="MODEL", help="model file, training run folder or checkpoint")
    ap.add_argument("--checkpoint", default="best", help="with a run folder: best | last (default best)")
    ap.add_argument("--device", help="cuda, mps, cpu (default: cuda > mps > cpu)")
    ap.add_argument("--config", required=True, help="patient JSON config (eurelaps_lung)")
    drive = ap.add_mutually_exclusive_group()
    drive.add_argument("--collapse", metavar="PERCENT|target",
                       help="collapse %% (100 * (1 - V_collapsed / V_inflated)), or 'target' = that of inputs.collapsed")
    drive.add_argument("--p0", type=float, metavar="PA", help="released pressure p0 [Pa]: the collapse %% is the result")
    ap.add_argument("--E", type=float, metavar="PA", help="E [Pa] instead of the config's (with --p0: eurelaps_lung's "
                    "default)")
    ap.add_argument("--emphysema", choices=("yes", "no"), help="does the CT show emphysema (your reading)")
    ap.add_argument("--ct-density", type=float, metavar="KG_M3", help="density of the inflated lung on the CT")
    ap.add_argument("--ct-emphysema", type=float, metavar="PERCENT", help="emphysema volume on the CT, LAA%%-950")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--params", metavar="FILE", help="rule file of lung_collapse's main_calibrate.py")
    src.add_argument("--from-fit", metavar="RUN", help="physics of this patient's fit run (output_dir/runs/RUN)")
    ap.add_argument("--model", choices=("fast", "fraction"),
                    help="eurelaps_lung's model (default: the config's own); fraction needs a surrogate trained on it")
    ap.add_argument("--run", default="predict_gnn", help="run name (output_dir/runs/<run>)")
    ap.add_argument("--frames", type=int, help="collapse sequence frames (0 = none; default: the config's)")
    ap.add_argument("--steps", nargs="+", choices=("ct", "geometry", "hilum", "fem_setup"),
                    help="rebuild these geometry steps first (default: only when problem.npz is missing)")
    for name in STRUCTURES:
        ap.add_argument("--" + name, metavar="FILE", help="%s surface inside the lung, carried by the predicted "
                        "displacement" % name)
    ap.add_argument("--set", nargs="+", metavar="KEY=VALUE", default=[], help="override config keys (eurelaps_lung)")
    ap.add_argument("--threads", type=int, help="CPU threads (default: available CPUs)")
    a = ap.parse_args(argv)

    collapse = a.collapse
    if collapse is not None and collapse != "target":
        try:
            collapse = float(collapse)
        except ValueError:
            ap.error("--collapse: a percentage or 'target'")
    set_threads(a.threads or available_cpus())
    from eurelaps_gnn.inference.predict import run
    try:
        s = run(a.config, a.gnn, collapse=collapse, p0=a.p0, E=a.E, frames=a.frames, run_name=a.run, device=a.device,
                checkpoint=a.checkpoint, model=a.model, params=a.params, from_fit=a.from_fit, steps=a.steps,
                overrides=a.set, emphysema=None if a.emphysema is None else a.emphysema == "yes",
                ct_density=a.ct_density, ct_emphysema=a.ct_emphysema,
                structures={k: getattr(a, k) for k in STRUCTURES if getattr(a, k)})
    except ValueError as e:
        sys.exit(str(e))
    print("collapse %.1f %%, q0 %.4f, E %.0f Pa%s" % (
        s["collapse_percent"], s["physics"]["q0"], s["physics"]["E_Pa"],
        "; %d warning(s) outside the training data" % len(s["outside_training"]) if s.get("outside_training") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
