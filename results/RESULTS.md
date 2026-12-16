# Results: GNN surrogate of the eurelaps_lung FEM

Running record of all results: trainings, evaluations and the decisions they led to. The newest entries are at
the top of each section. The numbers are copied from the server outputs (`train_status.py`, `main_evaluate.py`,
`cache_status.py`). The full files are on the server under `/home/jovyan/Dataset_Lungs/GNN/{runs,eval}`.

Error = per-frame mean nodal error [mm] against the FEM, on free nodes. "rel" = that error divided by the mean
FEM displacement.

## Current picture (2026-12-15, night: evaluations v2, final checkpoints)

- **Best models: exp1_mirror_v1 and exp2_v1**, by different strengths.
  - Mirror: best on val (2.50 mm) and on the cohort against the FEM (5.04 mm); better than exp1 on 14/18 val
    lungs and 13/16 cohort lungs, on both sides (val left 2.47 → 2.22, right 2.96 → 2.79). The anatomical doubt
    (GNN_PLAN.md 3.3) does not show in the data.
  - exp2 (data + physics): cohort 5.07 mm (better than exp1 on 15/16 lungs), and by far the most admissible
    (inverted tets per frame 0.20 against 1.33 for the mirror, tets below φ 60 against 214). The mirror is the
    least admissible on the cohort.
- **Validation (val_v2, 1800 frames, same for all):** mirror 2.50, exp1 2.72, adm 2.72, lc40 2.76, exp2 2.80,
  lc20 2.95, lc10 3.50 mm. Learning curve flattening (−0.04 mm for the last 11 patients).
- **Surrogate against FEM on the cohort (cohort_fem_v2):** 5.0-6.0 mm, about twice val: the domain gap stays.
  Data-only runs vary most on karl08 (8.0-11.6 mm), karl02, karl17.
- **Against the real collapsed lungs, at the real collapse % (cohort_real_v2, 15 lungs):** every network within
  0.5 mm of the FEM (loo_on003 7.97 mm; baseline 13.46). exp2 +0.09 mm [−0.47, +0.65], lc40 +0.12, mirror +0.15:
  no network distinguishable from the FEM. The surrogate can replace the FEM for the surface prediction.
- **With the fitted loads (cohort_real_fit_v2, 16 lungs):** the networks are 0.6-1.2 mm worse than the FEM
  fitE_on003 (7.28 mm); exp2 +0.64 [−0.16, +1.45] and lc40 +0.74 the only ones whose interval includes 0.
  The inverse use (fitted parameters) is where the GNN still loses.
- **patient_2 (86 % collapse):** only the mirror reaches the collapse % (85.9 %), with ASSD 16.0 mm against the
  FEM's 9.9: reached, but a poor shape. The others saturate at volume ratio 0.165-0.195.
- **Physics only (exp3, evaluated 2026-12-16):** val 11.26 mm (4x exp1), cohort vs FEM 14.4 mm. It never inverts a
  tet, but it is too stiff: it under-collapses every frame (val collapse % error 8.3, always short of the FEM), and
  on the real lungs it fails to reach the collapse % on 6 of 16 (loo: +3.75 mm against the FEM on the other 10).
  Not a path on its own: the physics is useful as a regulariser of the data (exp2).
- **Next:** LUNA16 (phase 1) with the mirror on; exp2's physics term to keep the admissibility.

## Training runs

All runs: `mgn_physicsnemo`, hidden 128, 15 blocks, sum aggregation; generation `gen_v1` (inflated turn only);
split by patient. Validation error from `train_status.py` (best epoch so far when read).

2026-12-15 14:55 and 21:44, `train_status.py`:

| Run | What | Val best [mm] (epoch) | p95 best | Last (ep 99) | min / epoch |
|---|---|---|---|---|---|
| exp1_v1 | data loss only, all (~51) training patients | 2.72 (89) | 6.6 | 2.72 | 3.6 |
| exp1_adm_v1 | data + admissibility | 2.72 (89) | 6.8 | 2.73 | 4.1 |
| exp1_lc10 | exp1, 10 training patients | 3.50 (49) | 8.1 | 3.50 | 2.7 |
| exp1_lc20 | exp1, 20 training patients | 2.95 (89) | 7.2 | 2.95 | 2.7 |
| exp1_lc40 | exp1, 40 training patients | 2.76 (84) | 6.8 | 2.77 | 2.7 |
| exp2_v1 | data + physics residual | 2.80 (94) | **6.3** | 2.81 | 7.7 |
| exp1_mirror_v1 | exp1 + left-right mirror (21:44) | **2.50 (89)** | **5.6** | 2.52 | 2.4 |
| exp3_v1 | physics only (residual + admissibility, no FEM data) (21:44; final from collect_results 12-16) | 11.26 (99) | 28.9 | 11.26 | 5.5 |

- Learning curve (val, same patients): 10 → 3.50, 20 → 2.95, 40 → 2.76, ~51 → 2.72 mm. The gain per doubling
  falls (−0.55, then −0.19, then −0.04 for the last 11 patients): flattening around 2.6-2.7 mm with this model and
  these data. LUNA16 is not expected to lower the val error much; its point is the cohort (domain gap).
- Mirror (21:44): the best on val, 2.50 mm against 2.72 (−8 %), p95 5.6 against 6.6. Against the prior
  (GNN_PLAN.md 3.3: off by default, anatomically a hypothesis): to confirm on the cohort and per side before it
  goes into base.json.
- exp3 (physics only): 11.7 mm at epoch 49, about 4x exp1: the FEM data carry most of the accuracy.
- exp2: mean slightly above exp1 (2.80 vs 2.72), the lowest p95 (6.3); twice the time per epoch (7.7 min).
- The cohort evaluations of 2026-12-15 used lc40 at epoch 9 and exp2 at epoch 64: redo with the final best
  checkpoints (v2 below when pasted).

Earlier reads: exp1_v1 2.88 at epoch 36 and exp1_adm_v1 2.90 at epoch 31 (12-14 21:21); exp2_v1 2.95 at epoch 46
(12-15 07:47).

## Evaluations

### v2: all finished runs at their best checkpoint (2026-12-15 night, `results_v2.csv`)

`scripts/collect_results.py` on val_v2, cohort_fem_v2, cohort_real_v2, cohort_real_fit_v2 (7 runs). exp3_v1 evaluated
alone on 2026-12-16 (names `*_v2_exp3`, `results_v2_exp3.csv`, same frames): its rows below are marked (12-16).

Validation patients (val_v2, 1800 frames, signature e8881fa945):

| Run | all | nsclc_rg | spie_aapm | p95 | rel | coll. % err | inverted tets / frame | tets < φ | frames with inverted |
|---|---|---|---|---|---|---|---|---|---|
| exp1_mirror_v1 | **2.50** | 2.63 | 2.44 | **5.60** | 0.197 | 0.78 | 0.37 | 113.3 | 173 |
| exp1_v1 | 2.72 | 2.94 | 2.60 | 6.64 | 0.212 | 0.70 | 0.68 | 106.7 | 210 |
| exp1_adm_v1 | 2.72 | 2.96 | 2.60 | 6.81 | 0.212 | 0.82 | 0.29 | 33.0 | 79 |
| exp1_lc40 | 2.76 | 3.10 | 2.59 | 6.75 | 0.216 | 0.77 | 0.56 | 102.8 | 213 |
| exp2_v1 | 2.80 | 2.99 | 2.70 | 6.32 | 0.220 | 1.25 | **0.19** | **7.5** | **47** |
| exp1_lc20 | 2.95 | 3.25 | 2.80 | 7.22 | 0.227 | 0.77 | 0.37 | 106.4 | 181 |
| exp1_lc10 | 3.50 | 4.04 | 3.23 | 8.10 | 0.285 | 1.11 | 0.67 | 102.1 | 221 |
| exp3_v1 (12-16) | 11.26 | 11.96 | 10.92 | 28.87 | 0.770 | 8.26 | 0.00 | 0.09 | 0 |

Per side (mean of the 9 lungs per side): exp1 left 2.47 / right 2.96; mirror 2.22 / 2.79; exp2 2.54 / 3.06.
Paired per lung against exp1_v1: mirror −0.21 mm (better on 14/18), exp2 +0.08 (5/18), lc40 +0.04 (7/18),
adm 0.00 (10/18), lc20 +0.24 (4/18).

Cohort against the FEM (cohort_fem_v2, 3187 frames, 16 lungs):

| Run | all | CZ | HD | p95 | rel | coll. % err | inverted tets / frame | tets < φ | frames with inverted |
|---|---|---|---|---|---|---|---|---|---|
| exp1_mirror_v1 | **5.04** | 5.34 | 4.94 | 12.44 | 0.313 | 2.00 | 1.33 | 214.5 | 372 |
| exp2_v1 | 5.07 | 5.42 | 4.95 | 12.35 | 0.314 | 2.52 | **0.20** | **59.6** | **142** |
| exp1_lc20 | 5.19 | 5.45 | 5.11 | 11.93 | 0.318 | 1.80 | 0.89 | 129.5 | 332 |
| exp1_lc40 | 5.47 | 5.46 | 5.47 | 12.65 | 0.344 | 2.01 | 0.99 | 171.1 | 354 |
| exp1_adm_v1 | 5.66 | 5.82 | 5.61 | 13.71 | 0.356 | 2.18 | 0.45 | 84.8 | 218 |
| exp1_v1 | 5.79 | 5.88 | 5.76 | 14.12 | 0.362 | 1.99 | 1.09 | 162.1 | 401 |
| exp1_lc10 | 5.95 | 6.01 | 5.94 | 14.26 | 0.383 | 2.56 | 1.03 | 94.5 | 454 |
| exp3_v1 (12-16) | 14.42 | 16.87 | 13.61 | 35.99 | 0.808 | 10.11 | 0.00 | 2.3 | 0 |

Paired per lung against exp1_v1: mirror −0.75 mm (13/16 better), exp2 −0.72 (15/16), lc20 −0.59 (9/16),
lc40 −0.32 (8/16), adm −0.13 (9/16). Per lung [mm] (exp1 / mirror / exp2 / lc40): karl08 11.6 / 8.9 / 8.0 / 8.8,
karl02 6.8 / 5.1 / 5.4 / 7.1, patient_2 9.5 / 8.0 / 8.4 / 8.9, karl19 6.7 / 7.4 / 6.9 / 7.2 (the mirror worse),
karl17 6.7 / 6.1 / 6.0 / 4.8.

Cohort against the real lungs, real collapse %, loo_on003 E (cohort_real_v2; 15 lungs common to all runs:
patient_2 reached only by the mirror). FEM loo_on003 7.97 mm, baseline 13.46. GNN − FEM per lung, mean
[95 % CI, t with 14 df], lungs where the GNN is better:

| Run | ASSD [mm] | GNN − FEM | better | HD only |
|---|---|---|---|---|
| exp2_v1 | 8.06 | +0.09 [−0.47, +0.65] | 8/15 | +0.09 |
| exp1_lc40 | 8.09 | +0.12 [−0.35, +0.59] | 8/15 | +0.13 |
| exp1_mirror_v1 | 8.12 | +0.15 [−0.27, +0.58] | 6/15 | +0.12 |
| exp1_lc20 | 8.12 | +0.15 [−0.35, +0.65] | 5/15 | +0.11 |
| exp1_lc10 | 8.24 | +0.27 [−0.17, +0.71] | 3/15 | +0.18 |
| exp1_adm_v1 | 8.37 | +0.40 [−0.23, +1.03] | 3/15 | +0.39 |
| exp1_v1 | 8.40 | +0.44 [−0.29, +1.16] | 5/15 | +0.44 |
| exp3_v1 (12-16, its 10 lungs) | 11.35 | +3.75 [+0.53, +6.97] | 1/10 | +2.03 |

patient_2 with the mirror: collapse 85.9 % (real 86.3 %), ASSD 16.0 mm against loo_on003 9.93 (outside the
training range: flagged).

With the fitted loads (cohort_real_fit_v2, 16 lungs; FEM fitE_on003 7.28 mm, baseline 15.25):

| Run | ASSD [mm] | GNN − FEM | better | HD only |
|---|---|---|---|---|
| exp2_v1 | 7.92 | +0.64 [−0.16, +1.45] | 6/16 | +0.40 |
| exp1_mirror_v1 | 7.97 | +0.70 [+0.10, +1.30] | 3/16 | +0.53 |
| exp1_lc40 | 8.01 | +0.74 [−0.38, +1.86] | 7/16 | +0.32 |
| exp1_adm_v1 | 8.23 | +0.95 [+0.07, +1.84] | 3/16 | +0.65 |
| exp1_lc20 | 8.27 | +1.00 [+0.03, +1.97] | 3/16 | +0.63 |
| exp1_v1 | 8.30 | +1.02 [+0.07, +1.98] | 3/16 | +0.72 |
| exp1_lc10 | 8.46 | +1.19 [+0.03, +2.35] | 3/16 | +0.68 |
| exp3_v1 (12-16) | 12.74 | +5.47 [+2.24, +8.69] | 1/16 | +3.89 |

exp3_v1 (physics only, 12-16): on every val lung the collapse % falls short of the FEM's (signed error −4.7 to
−10.3); zero inverted tets. cohort_real: the collapse % not reached on 6 of 16 (karl02, karl04, karl10, karl19,
karl20, patient_2: volume ratio stuck at 0.40-0.55 after 15 solves); FEM loo_on003 on its 10 lungs 7.60 mm.
cohort_real_fit: at the fitted loads it collapses less than the FEM (karl02 30 % against 49, karl04 29 against 48),
worst patient_2 33.0 mm, karl19 16.6, karl20 16.8, karl23 18.4.

### Validation patients (`configs/evaluate/val.json`, name val_v1)

v1 (2026-12-15 afternoon): lc40 at epoch 9, exp2 at epoch 64; superseded by v2 above.

The validation patients also chose the best checkpoint, so this is a validation error, not a test error.

**All runs, 2026-12-15** (the same 1800 frames, 18 lungs, frame set e8881fa945; best checkpoints as they were
at that moment: lc20, lc40 and exp2 possibly not finished, to check with train_status):

| Run | err mean | p95 | rel | Collapse % abs | Inverted tets / frame | Tets < φ / frame | Frames with inverted tets |
|---|---|---|---|---|---|---|---|
| exp1_v1 | **2.72** | 6.64 | 0.212 | **0.70** | 0.68 | 106.7 | 210 |
| exp1_adm_v1 | **2.72** | 6.81 | 0.212 | 0.82 | 0.29 | 33.0 | 79 |
| exp2_v1 | 2.82 | **6.28** | 0.224 | 1.36 | **0.15** | **6.4** | **48** |
| exp1_lc20 | 2.95 | 7.22 | 0.227 | 0.77 | 0.37 | 106.4 | 181 |
| exp1_lc10 | 3.50 | 8.10 | 0.285 | 1.11 | 0.67 | 102.1 | 221 |
| exp1_lc40 | 3.84 | 8.03 | 0.325 | 1.74 | 0.67 | 96.2 | 176 |

nsclc_rg (6 lungs) is about 0.35 mm worse than spie_aapm (12) for every run.

**exp1_adm_v1** (best checkpoint, epoch 89): 18 lungs, 1800 frames (frame set e8881fa945)

| | Frames | Error mean | p95 | Max | Collapse % abs error |
|---|---|---|---|---|---|
| all | 1800 | 2.72 | 6.81 | 19.29 | 0.82 |
| supine | 900 | 3.12 | 7.69 | 14.20 | 0.93 |
| cone | 380 | 2.58 | 5.35 | 19.29 | 0.74 |
| lateral_up | 520 | 2.13 | 5.75 | 8.44 | 0.69 |

- **Load:**
  - The error grows with q0, from 1.91 mm (q0 < 0.2) to 4.16 mm (q0 1.2-1.5).
  - It grows with the frame, from 1.09 mm at frame 0 to 4.00 mm at frame 9.
  - The relative error falls with load, from 0.24 to 0.17. Small loads are the worst in relative terms: an
    absolute floor of about 1 mm.
- **Hilum distance** (error per node):

  | Distance | Error | Relative |
  |---|---|---|
  | 0-25 mm | 1.43 | 0.243 |
  | 25-50 mm | 2.13 | 0.200 |
  | 50-75 mm | 2.77 | 0.176 |
  | 75-100 mm | 3.36 | 0.164 |
  | 100-125 mm | 3.98 | 0.158 |
  | 125-150 mm | 4.28 | 0.144 |
  | 150-200 mm | 5.18 | 0.150 |

- **Worst lungs:**
  - nsclc_rg_R01-023_right: 4.26 mm. Also on the Slicer check list.
  - spie_aapm_LUNGx-CT060_right: 4.19 mm. Its worst frame is a cone run with E 244 Pa, u max 127 mm.
  - spie_aapm_LUNGx-CT007_right: 3.56 mm on only 8 mm of mean displacement (rel about 0.44), with the largest
    collapse % error (1.51). To check in Slicer.
- **Best lung:** spie_aapm_LUNGx-CT006_left, 1.45 mm.

Other runs: to add from the val_v1 comparison table.

### Cohort against the FEM (`cohort_fem.json`, name cohort_fem_v1)

The FEM runs are generation `cache_test/gen_cohort_v1`, finished 2026-12-15:

- **Runs:** 320 (16 lungs × 20); 315 ok, 5 solver failures (1.6 %), whose partial frames are kept.
- **Frames:** 3187.
- **Solve time:** 7 / 15 / 50 s (p5 / 50 / 95).
- **Final volume ratio:** 0.16 / 0.54 / 0.84 (p5 / 50 / 95).
- **Positions:** supine 160, lateral_up 99, cone 61.

**2026-12-15** (3187 frames, 16 lungs; the same checkpoints as val_v1). Best epochs evaluated: exp1_v1 89,
exp1_adm_v1 89, exp1_lc10 49, exp1_lc20 89, **exp1_lc40 9** (unfinished), **exp2_v1 64** (unfinished):

| Run | err mean | HD (12) | CZ (4) | p95 | max | rel | Collapse % abs | Inverted / frame | < φ / frame | Frames inverted |
|---|---|---|---|---|---|---|---|---|---|---|
| exp2_v1 | **5.06** | **4.98** | **5.33** | 12.23 | 72.9 | **0.313** | 2.61 | **0.23** | **54.5** | **140** |
| exp1_lc40 | 5.11 | 4.99 | 5.44 | **11.83** | 82.0 | 0.324 | 1.93 | 0.88 | 167.8 | 433 |
| exp1_lc20 | 5.19 | 5.11 | 5.45 | 11.93 | 77.9 | 0.318 | **1.80** | 0.89 | 129.5 | 332 |
| exp1_adm_v1 | 5.66 | 5.61 | 5.82 | 13.71 | 85.2 | 0.356 | 2.18 | 0.45 | 84.8 | 218 |
| exp1_v1 | 5.79 | 5.76 | 5.88 | 14.12 | 90.5 | 0.362 | 1.99 | 1.09 | 162.1 | 401 |
| exp1_lc10 | 5.95 | 5.94 | 6.01 | 14.26 | 93.3 | 0.383 | 2.56 | 1.03 | 94.5 | 454 |

- **Generalisation gap:** the error on the cohort is about twice the validation error (5.1-6.0 mm against 2.7-3.8,
  rel 0.31-0.38 against 0.21-0.33). The cohort geometries differ from the training ones.
- **The ranking inverts:** the best on val (exp1_v1, exp1_adm_v1) are among the worst on the cohort; lc40, the worst
  on val, is the second best on the cohort.
- **Physics loss (exp2):** best on the cohort and by far the most admissible (inverted tets ÷4-5, tets below φ
  ÷3).
- **Mirror augmentation (exp1_mirror_v1):** best on val, 2.50 mm (p95 5.6) against 2.72 (6.6). Cohort and
  per-side check pending.
- **Physics only (exp3, running):** about 11.7 mm on val: far from the data-trained runs.
- **Admissibility term (exp1_adm):** halves the inverted tets against exp1_v1, on both val and cohort, at the same
  error.

Per lung, err mean [mm]:

| Lung | v1 | adm | lc10 | lc20 | lc40 (ep 9) | exp2 (ep 64) | u mean FEM |
|---|---|---|---|---|---|---|---|
| karl01 | 3.37 | 3.43 | 4.07 | 3.09 | 2.91 | 2.97 | 14.66 |
| karl02 | 6.83 | 6.65 | 6.15 | 6.90 | 5.23 | 5.67 | 20.13 |
| karl04 | 6.11 | 6.17 | 5.87 | 6.12 | 5.39 | 5.63 | 20.98 |
| karl06 | 4.61 | 4.20 | 4.71 | 4.53 | 4.45 | 3.36 | 16.53 |
| **karl08** | **11.59** | **10.51** | **11.70** | 7.12 | 6.21 | 7.71 | 14.65 |
| karl10 | 6.38 | 6.27 | 6.42 | 5.16 | 5.72 | 5.49 | 18.98 |
| karl17 | 6.74 | 6.89 | 5.72 | 4.76 | 4.64 | 5.59 | 15.71 |
| karl18 | 3.12 | 3.14 | 3.59 | 3.35 | 3.72 | 3.19 | 13.89 |
| karl19 | 6.72 | 6.42 | 8.04 | 6.80 | 7.54 | 7.23 | 19.76 |
| karl20 | 5.70 | 5.76 | 5.91 | 5.75 | 5.85 | 5.38 | 19.41 |
| karl23 | 4.29 | 4.26 | 4.08 | 3.76 | 4.22 | 3.90 | 16.49 |
| karl24 | 3.64 | 3.65 | 5.04 | 4.02 | 4.12 | 3.66 | 18.46 |
| patient_1 | 4.77 | 4.76 | 5.20 | 4.85 | 4.88 | 4.48 | 19.92 |
| patient_10 | 4.08 | 4.03 | 4.29 | 3.73 | 4.09 | 3.84 | 19.94 |
| **patient_2** | 9.49 | 9.26 | 9.64 | 8.92 | 8.35 | 8.15 | 27.83 |
| patient_3 | 5.25 | 5.29 | 4.98 | 4.35 | 4.50 | 4.90 | 16.08 |

- **karl08** alone explains half of the difference between exp1_v1 and lc20 (11.6 against 7.1 mm), karl17 and karl10
  most of the rest. The runs disagree on a few lungs and agree within about 0.5 mm on the others: a variance on
  out-of-distribution geometries more than a trend with the number of patients.
- **By position** (exp2 / exp1_v1): lateral_up 4.02 / 4.39, cone 5.41 / 6.12, supine 5.58 / 6.53.
- **By hilum distance** (exp1_v1): rel 0.42 (0-25 mm), 0.35, 0.31, 0.32, 0.33, 0.33, 0.33, 0.36 (> 200 mm).
  Flat: the gap is global, not a reach problem. On val the same bins went 0.24 → 0.15.
- **Training lungs against the cohort** (prepare_report, p5 / median / p95):

  | | Training (135) | Cohort (16) |
  |---|---|---|
  | nodes | 565 / 820 / 1003 | 759 / 870 / **1267** |
  | tets | 1738 / 3278 / 4335 | 2927 / 3557 / **5906** |
  | clamped nodes | 27 / 42 / 67 | 20 / 36 / 56 |
  | phi | 0.111 / 0.185 / 0.338 | 0.105 / **0.228 / 0.388** |
  | CT density | 116 / 194 / 355 | 95 / 163 / 287 |

  The cohort lungs are larger, with smaller hilum clamps and a higher phi. patient_2 (u mean 27.8 mm, 86 %
  collapse) is the largest deformation.

### Cohort against the real collapsed lungs (2026-12-15)

Errors are network-to-real-lung distances [mm]:

- **ASSD:** average symmetric surface distance.
- **mean, p95:** fitted surface to target.
- **"no def.":** ASSD of the undeformed inflated lung, the baseline.
- **FEM columns:** the same distances for the FEM's own runs of that patient.

#### cohort_real_v1: the prediction (real collapse % reached by q0 search; E of the FEM's leave-one-out loo_on003)

15 lungs. patient_2 failed for every network: volume ratio 0.137 not reached, the closest was 0.16-0.18 at q0
1.9-3.7, outside the training range of q0 (up to 1.5).

| Run | ASSD all | HD (12) | CZ (3) | mean all | p95 all | Collapse gap [points] |
|---|---|---|---|---|---|---|
| exp1_lc40 | **7.90** | **7.78** | 8.42 | 9.37 | 26.42 | 0.08 |
| exp2_v1 | 8.03 | 7.93 | **8.42** | 9.56 | 27.31 | 0.12 |
| exp1_lc20 | 8.12 | 7.97 | 8.70 | 9.71 | 28.03 | 0.19 |
| exp1_lc10 | 8.24 | 8.04 | 9.01 | 9.77 | 27.41 | 0.17 |
| exp1_adm_v1 | 8.37 | 8.25 | 8.85 | 9.88 | 27.58 | 0.18 |
| exp1_v1 | 8.40 | 8.31 | 8.80 | 9.92 | 27.20 | 0.10 |
| FEM loo_on003 | 7.97 | 7.86 | 8.39 | | | |
| FEM fitE_on003 (fit, not a prediction) | 7.10 | 6.80 | 8.30 | | | |
| no deformation | 13.46 | 12.91 | 15.65 | | | |

Per lung (exp1_lc40 / FEM loo_on003 ASSD):

| | | | | | | | | | |
|---|---|---|---|---|---|---|---|---|---|
| karl01 5.11 / 5.38 | karl02 6.42 / 6.15 | karl04 10.80 / 8.81 | karl06 4.59 / 4.88 | karl08 6.24 / 6.48 | karl10 10.04 / 12.02 | karl17 5.76 / 6.58 | karl18 7.49 / 8.17 | karl19 9.36 / 8.71 | karl20 8.46 / 7.82 |
| karl23 13.31 / 13.37 | karl24 5.71 / 5.98 | patient_1 11.90 / 11.42 | patient_10 6.16 / 6.22 | patient_3 7.21 / 7.52 | | | | | |

- **Against the FEM:** the network is within ±1 mm of the FEM prediction on most lungs.
  - Better on karl10 (−2.0 mm) and karl17 (−0.8 mm).
  - Worse on karl04 (+2.0 mm).
  - Where the FEM prediction is bad, so is the network. karl23: 13.3 for both, against 7.3 for the FEM fit, which
    makes it a wrong leave-one-out E rather than a surrogate error.
- **karl08** is unstable across networks: 6.2 to 10.3 mm (exp1_v1 10.26, exp1_adm_v1 9.26). It accounts for most of
  the spread between runs. To look at in Slicer.
- **Collapse %:** reached within 0.1-0.5 points; the q0 search works.
- **Paired difference GNN − FEM loo_on003, ASSD per lung** (15 lungs, t 95 % CI):

  | Run | Mean | 95 % CI | Median | Range | GNN better on |
  |---|---|---|---|---|---|
  | exp2_v1 (epoch 64) | +0.06 | −0.51 … +0.63 | +0.05 | −2.68 … +1.50 | 7 / 15 |
  | exp1_lc20 | +0.15 | −0.35 … +0.65 | +0.22 | −2.19 … +1.40 | 5 / 15 |
  | exp1_v1 | +0.44 | −0.29 … +1.17 | +0.42 | −2.41 … +3.78 | 5 / 15 |

  On average the GNN equals the FEM within about ±0.6 mm, with ±1.5-2.7 mm per patient.

#### cohort_real_fit_v1: at the FEM fit's loads (E and q0 of fitE_on003, no search)

16 lungs. The cleanest test of the surrogate on real geometries: the same load as the FEM.

| Run | ASSD all | HD (12) | CZ (4) | Collapse gap to the real % [points] |
|---|---|---|---|---|
| exp1_lc40 | **7.87** | **7.04** | 10.38 | 4.9 |
| exp2_v1 | 7.91 | 7.21 | **10.03** | 4.6 |
| exp1_adm_v1 | 8.23 | 7.45 | 10.57 | 4.4 |
| exp1_lc20 | 8.27 | 7.43 | 10.81 | 5.3 |
| exp1_v1 | 8.30 | 7.52 | 10.63 | 4.4 |
| exp1_lc10 | 8.46 | 7.48 | 11.41 | 6.1 |
| FEM fitE_on003 | 7.28 | 6.80 | 8.70 | |
| no deformation | 15.25 | 12.91 | 22.26 | |

- **Margin over the FEM:** the networks lose 0.2-0.5 mm on HD at the same load.
- **CZ:** CZ is pulled down by patient_2. At the fit's q0 of 0.825, the networks collapse to 67-72 % against a
  real 86 %, with an ASSD of 15-19 mm against the FEM's 9.9.
- **Collapse at the same load:** it differs from the real % by about 4-6 points on average.
  - Largest gaps: karl19 76-78 % against 65 %, karl08 16-23 % against 28 %, karl04 43-47 % against 51 %, karl23
    41-46 % against 51 %.
  - Part of this may be the FEM fit's own collapse %, which is not shown in these tables. From now on the table
    prints "FEM %" beside each FEM run.
  - To quantify against the FEM itself: `cohort_fem`.

## Inference footprint (measured on the Mac, CPU, 2026-12-15)

| | Value |
|---|---|
| Parameters | 2.34 M (9.3 MB in float32; exported `mgn_torch` file) |
| Extra memory of a forward pass | about 130 MB (1200 nodes), about 170 MB (5000 nodes) |
| Time of a forward pass, 4 threads | 0.26 s (1200 nodes), 1.0 s (5000 nodes) |
| Prediction at a target collapse % | 5-10 forward passes (`find_q0`): a few seconds; the FEM takes 7-50 s on the server GPU |

## Generation throughput (server)

| Generation | Throughput | Conditions |
|---|---|---|
| gen_v1 (IDC public lungs) | about 1700 runs/h | no training in parallel (user, 2026-12-15) |
| gen_cohort_v1 (cohort) | 354 runs/h | trainings in parallel; larger lungs; 6 workers |
| gen_v1, `luna16_*` (2026-12-16 08:32) | 3171 runs/h overall, 3294 in the last 10 min (8 workers, ~410/h each) | no training in parallel after exp3; solve of an ok run p5/50/95 4/7/17 s, max 70 |

LUNA16 generation into gen_v1, `cache_status --lungs 'luna16_*' --target 50` (2026-12-16 08:32:38, 7:05:22 from the first run):

- runs 22484: ok 22445, failed 39 (solver, 0.2 %), error 0; lungs with runs 880 / 880; frames 224536.
- target 50: runs per lung min/median/max 25/26/26, 21516 missing, ETA 6:31:55 (about 15:00).
- collapse reached (ok runs, last frame): volume ratio p5/50/95 0.17/0.55/0.85; J_min 0.11/0.27/0.72.
- failures flat in q0 (0.1-0.2 % in every bin) and by position (cone 7 / 4518, lateral_up 13 / 6723, supine 19 / 11243).
- failures concentrated: `luna16_...212346425055214308006918165305_right` 26 (every run of that lung so far),
  `luna16_...154677396354641150280013275227_right` 7, three lungs with 1. The first is a broken lung (to check with
  `qc_lungs.py` and `--show`, then exclude); without it the solver failures are 13 of ~22460 runs.

## Prepare (server)

| Dataset | Test | Result |
|---|---|---|
| luna16 (2026-12-15) | 2 patients, `--workers 2` | 4/4 lungs ok in 2:21 (48-86 s per lung; CPU 72 s per lung); 778-927 nodes, rho 119-136, phi 0.113-0.129; fem_setups 21-26 MB per lung |

### QC of the LUNA16 lungs (`qc_lungs.py`, `qc_luna16.csv`, 2026-12-16)

880 lungs of 445 patients (10 patients with one side only). Flags: none 695, small 65, laa 25, density 9,
density + small 20, density + laa 66.

- volume p5/50/95 1306/2329/3767 mL (min 552, max 5161); rho 93/149/262 kg/m3 (63-538); LAA950 0.04/4.8/50.3 %
  (max 83.7: 91 lungs above 40 %, emphysema much more frequent than in IDC); nodes 660/840/1083 (521-1703).
- Expiration-like / dense and small (the IDC rule: rho > 300 and < 1500 mL): 20 lungs, 15 patients; 11 both
  sides, 4 one side only (154677..., 259123..., 897684..., 935683...: the other side normal, a unilateral
  disease rather than expiration). `154677..._right` (7 generation failures) is one of them.
- `212346..._right` (26/26 runs failed): QC normal (768 nodes, rho 207, 1786 mL); the cause is not in the QC.
- `104780906...` and `264090899...`: identical lungs on both sides (nodes, tets, volume, rho): the same CT under
  two series UIDs.
- 21 lungs closed at 3 mm (merge.json rejected), merge ratio 0.996-1.005; 24 lungs with 3-9 components.
- Dense but not small, kept: `211956..._right` (rho 346, 1922 mL; left side normal), `943403..._right` (385,
  1718; excluded with its patient).

Excluded in `train/base_luna16.json` (33 lungs): the 15 patients by the IDC rule, whole (30 lungs), the failing
lung, the duplicate `264090899...` (both sides). laa and small alone are kept, as on IDC.

## Decisions taken from the results

- **2026-12-15 (question: can the GNN replace the FEM on the clinical data?):** for the surface of the collapsed lung
  at a given collapse %, it is equivalent on average: exp2 against the FEM leave-one-out +0.06 mm ASSD, CI ±0.57.
  Not yet as a full replacement:
  - the internal field differs from the FEM by 5-6 mm (cohort_fem), which matters for tumour tracking;
  - collapses beyond the training range fail (patient_2, 86 %);
  - some frames have inverted tets;
  - the inverse use, at the fit's loads, is 0.6-0.8 mm worse than the FEM.

- **2026-12-15:** the surrogate's prediction of the real lung is as good as the FEM's (7.9 against 7.97 mm ASSD,
  leave-one-out E). Its remaining error against reality is mostly the model's (E, q0), not the surrogate's.
- **2026-12-15:** no neural operator for the reach to far nodes. The hilum-distance analysis shows no reach
  problem: the relative error falls with distance.
- **2026-12-15:** the test lungs' FEM runs go to a separate cache folder, `cache_test`, never next to the training
  generations.

## To check

- patient_2 (CZ, 86 % collapse): outside the training data (volume ratio 0.137). Either more extreme collapses in
  the generator (q0 above 1.5 or a lower E), or declare it out of range.
- karl08: unstable across networks (6.2-10.3 mm); karl04 and karl19: collapse % at the fit's load far from the
  FEM's?

- In Slicer: R01-023 (right), CT007 (right), CT060 (right), CT004.
- exp1 vs exp1_adm: the inverted tets and the fraction of tets below phi, from the comparison table.
- The learning curve with lc40 and the final lc20.
