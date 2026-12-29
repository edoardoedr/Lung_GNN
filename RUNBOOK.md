# RUNBOOK

The commands to run on the server next, in order, ready to copy. What each step is for is in [NEXT.md](NEXT.md); its
results go in [results/RESULTS.md](results/RESULTS.md) (paste them to Claude). Tick a step when done; a finished
section leaves this file once its results are in RESULTS.md (the earlier steps: git history of this file).

Every terminal starts with:

```bash
cd ~/Lung_project/Lung_GNN && conda activate lunggnn
G=/home/jovyan/Dataset_Lungs/GNN
```

Long commands run under `nohup ... &` (they survive a closed terminal), or as a hub job from the Mac
(`hub -b NAME 'bash ~/queues/<script>.sh'`, status `hub -s NAME`): the queue scripts live in `~/queues/` (outside the
repository) and source `~/queues/common.sh` (conda, `$G`, the helpers `ev CONFIG NAME [RUNS]`, `stepval`, `le`).

## 0. Update the code (after each commit on the Mac)

Both repositories: the GNN, and lung_collapse (eurelaps_lung, installed editable: a pull is enough).

```bash
git -C ~/Lung_project/Lung_GNN pull --ff-only
git -C ~/Lung_project/lung_collapse pull --ff-only
```

## 1. Running now (launched 2026-12-29 ~08:34 UTC, commit 45b8364)

Four hub jobs in parallel; their scripts in `~/queues/`, each evaluation's log in `$G/eval/<name>.log`. The fraction
test set, as the 10 mm final table: against the FEM on runs of the training law (`gen_cohort_fraction_v1`) and
against the real lungs at the FEM fraction fits' loads (`FEM_v4_vessels_{HD,CZ}`: `fitE_frac100` 16 / 16,
`loo_frac100b` 14 / 16, none for karl10 and patient_2). The real-lung evaluations write the predictions into each
patient's `output_dir/runs/gnn_<name>_<run>/` (as at 10 mm).

```bash
python scripts/train_status.py $G/runs --watch 600
python scripts/cache_status.py $G/cache_test/gen_cohort_fraction_v1
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```

- [x] **A** `fraction_test_20261229` (`fraction_test.sh`), 4a: exp_no_transolver_fast (10 mm) through `main_evaluate`
  (2026-12-29 08:35 UTC: val 1.93, cohort 3.64, real 8.02 / fit 7.99; `results/csv/results_transolver_v1.csv`).
- [ ] **A**, 4b: the fraction test runs, 16 cohort lungs x 20 runs, the fraction law (~1-2 h); writes
  `~/queues/gen_cohort_fraction_v1.done` when over (jobs C and D wait for it):

```bash
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_test_fraction/*" \
  --cache $G/cache_test --generation gen_cohort_fraction_v1 --target 20 --workers 12 --device cuda \
  --solver-cache 1 > $G/gen_cohort_fraction_v1.log 2>&1 &
```

- [ ] **A**, 4c: exp1_fraction on the test set (`cohort_fem_fraction_v1`, `cohort_real_fit_fraction_v1`,
  `cohort_real_fraction_v1`), e.g.

```bash
python main_evaluate.py --config configs/evaluate/cohort_real_fit_fraction.json \
  --set runs="[\"$G/runs/exp1_fraction\"]" name=cohort_real_fit_fraction_v1
```

- [ ] **B** `transolver_fraction_20261229` (`transolver_fraction.sh`), 4d: Transolver fraction
  (`configs/train/exp_no_transolver_fraction.json`, exp1_fraction's loss, budget and frames). Smoke exit 0, step_s
  0.238 beside the generation; training since 08:35 UTC (log `$G/runs/exp_no_transolver_fraction.log`).
- [ ] **C** `exp2_fraction_20261229` (`exp2_fraction.sh`), 4e: after 4b, exp2_fraction full length (100 x 500, ~55 h
  at 3.78 s / step; the user, 2026-12-29), log `$G/runs/exp2_fraction.log`; then, once every other job is done, 4f:
  `val_fraction_v2` (Transolver fraction, exp2_fraction) and `cohort_fem_fraction_v2`, `cohort_real_fit_fraction_v2`,
  `cohort_real_fraction_v2` on every `exp*_fraction`.
- [ ] **D** `exp1_admissible_fraction_20261229` (`exp1_admissible_fraction.sh`), 4g: pulls until
  `configs/train/exp1_admissible_fraction.json` is pushed, waits for 4b, then trains beside C and B
  (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; ~30 + 35 + 10 GB of 80), then `val_fraction_adm_v1`,
  `cohort_fem_fraction_adm_v1`, `cohort_real_fit_fraction_adm_v1`, `cohort_real_fraction_adm_v1`.

After each group of evaluations: one CSV (a new name each time, never `-f` over an old one), into `results/csv/`,
`results/runs.json`, then `python3 scripts/results_tables.py` on the Mac:

```bash
python scripts/collect_results.py --eval $G/eval --runs $G/runs \
  --names val_fraction_v1 cohort_fem_fraction_v1 cohort_real_fraction_v1 cohort_real_fit_fraction_v1 \
  --out $G/results_fraction_v1.csv
```

## 2. Next to launch (NEXT.md "To do", in order; commands when the code is there)

- [ ] exp1_admissible_luna16 (proposed: the 10 mm admissibility row on IDC + LUNA16 as the others; ~4 h).
- [ ] GeoTransolver, 10 mm then 3.5 mm (phase C; code first).
- [ ] GINO, 10 mm then 3.5 mm (phase D; code first).
