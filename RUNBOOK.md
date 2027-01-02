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
- [x] (2026-12-29 12:02 UTC: 277 / 320 ok, 43 failed) **A**, 4b: the fraction test runs, 16 cohort lungs x 20 runs, the fraction law (~1-2 h); writes
  `~/queues/gen_cohort_fraction_v1.done` when over (jobs C and D wait for it):

```bash
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_test_fraction/*" \
  --cache $G/cache_test --generation gen_cohort_fraction_v1 --target 20 --workers 12 --device cuda \
  --solver-cache 1 > $G/gen_cohort_fraction_v1.log 2>&1 &
```

- [x] (2026-12-29 12:31 UTC: cohort vs FEM 5.71, real 7.13 / fit 7.91; `results_fraction_v1.csv`) **A**, 4c: exp1_fraction on the test set (`cohort_fem_fraction_v1`, `cohort_real_fit_fraction_v1`,
  `cohort_real_fraction_v1`), e.g.

```bash
python main_evaluate.py --config configs/evaluate/cohort_real_fit_fraction.json \
  --set runs="[\"$G/runs/exp1_fraction\"]" name=cohort_real_fit_fraction_v1
```

- [x] (2026-12-29 16:11 UTC: val 2.83, cohort vs FEM 5.14, real 7.62 / fit 8.33; `results_fraction_transolver_v1.csv`) **B** `transolver_fraction_20261229` (`transolver_fraction.sh`), 4d: Transolver fraction
  (`configs/train/exp_no_transolver_fraction.json`, exp1_fraction's loss, budget and frames). Smoke exit 0, step_s
  0.238 beside the generation; training since 08:35 UTC (log `$G/runs/exp_no_transolver_fraction.log`).
- [x] (2026-12-31: finished 19:00 UTC, val 3.77; 4f exit 0 at 19:36; `results_2027-01-01.csv`) **C** `exp2_fraction_20261229` (`exp2_fraction.sh`), 4e: after 4b, exp2_fraction full length (100 x 500, ~55 h
  at 3.78 s / step; the user, 2026-12-29), log `$G/runs/exp2_fraction.log`; then, once every other job is done, 4f:
  `val_fraction_v2` (Transolver fraction, exp2_fraction) and `cohort_fem_fraction_v2`, `cohort_real_fit_fraction_v2`,
  `cohort_real_fraction_v2` on every `exp*_fraction`.
- [ ] **E** `exp1_admissible_fraction_20261229d` (`exp1_admissible_fraction_after_exp2.sh`, the user 2026-12-29: in
  sequence): waits for job C (exp2_fraction, then 4f; ~1 Jan), then exp1_admissible_fraction alone on the GPU (~17 h)
  and its evaluations `val_fraction_adm_v1`, `cohort_fem_fraction_adm_v1`, `cohort_real_fit_fraction_adm_v1`,
  `cohort_real_fraction_adm_v1`. Two earlier attempts beside exp2_fraction ran out of GPU memory (12:06, 16:24 UTC;
  jobs D, D2: RESULTS.md "exp1_admissible_fraction"). **Killed at epoch 4 by the server restart of 2026-12-31 21:17
  UTC** (F and G too): `last.pt` = epoch 3.
- [ ] **Lanes** (the user, 2027-01-01: two lanes in parallel on the GPU; scripts `~/queues/lanes_common.sh`,
  `lane1.sh`, `lane2.sh`, copies in the Mac's scratchpad; both with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`),
  started 2027-01-01 17:56 UTC at commit 5ba9fb0 (the sequential `after_restart.sh` was not launched):
  - **lane1_20270101**: exp1_admissible_fraction `--resume` from epoch 4 (log appended, ~16 h), its four
    `*_fraction_adm_v1` evaluations (marker `lane1_adm.done`), then GeoTransolver 3.5 mm (smoke, training,
    `*_fraction_geotransolver_v1`).
  - **lane2_20270101**: once admissible has done an epoch after the resume and 15 GB are free: the contract test
    (`$G/runs/operators_contract.log`, GPU), GeoTransolver 10 mm (`*_geotransolver_v1`), GINO 10 mm (`*_gino_v1`);
    then, once lane 1's admissible part is over and 30 GB are free, GINO 3.5 mm (`*_fraction_gino_v1`).
  - Jobs F (`geotransolver.sh`) and G (`gino.sh`) are replaced by the lanes: not to be relaunched.
  - **Both killed by a server restart at 2027-01-01 20:00 UTC**. Done before it: contract test 11/11 ✅, GeoTransolver
    10 mm smoke ✅ (step_s 0.44). `last.pt`: admissible epoch 6, GeoTransolver 10 mm epoch 16. To resume:
    `lane1.sh` as it is (it resumes admissible) and `lane2b.sh` (GeoTransolver 10 mm `--resume`, then as lane2.sh
    without the contract test): `hub -p .../lane2b.sh queues/lane2b.sh`, then
    `hub -b lane1_20270102 'bash ~/queues/lane1.sh'` and `hub -b lane2b_20270102 'bash ~/queues/lane2b.sh'`.
    **Relaunched 2027-01-02 07:57 UTC** (the user), commit 5ba9fb0: jobs `lane1_20270102`, `lane2b_20270102`.
  - 2027-01-02 09:37 UTC: `lane1_20270102` stopped (admissible filled the container's 128 GB RAM: `residual_cache`
    null, the likely cause of the restarts); **`lane1b_20270102`** (`~/queues/lane1b.sh`) resumes it from epoch 9 with
    `residual_cache` 256 / `residual_device_cache` 64, then its evaluations and GeoTransolver 3.5 mm.

After each group of evaluations, on the Mac: `python3 scripts/update_results.py` (collects, downloads, rewrites the final
table, PER_PATIENT.md, STATISTICS.md).

## 2. Next to launch (NEXT.md "To do", in order; commands when the code is there)

- [ ] exp1_admissible_luna16 (config ready 2026-12-31: the 10 mm admissibility row on IDC + LUNA16 as the others; ~5 h).
- [ ] **F** GeoTransolver, 10 mm then 3.5 mm (phase C, code written 2026-12-29): `~/queues/geotransolver.sh` waits
  for job E, then the contract test (`tests/test_models.py` on the real PhysicsNeMo, log
  `$G/runs/geotransolver_contract.log`), and per mesh smoke → training → four evaluations
  (`*_geotransolver_v1`, `*_fraction_geotransolver_v1`). After the push and `git pull --ff-only` (no job may be
  between pulls: E pulls itself before its training):
  ```bash
  hub -p /private/tmp/claude-501/s/381012320758/scratchpad/geotransolver.sh queues/geotransolver.sh
  hub -b geotransolver_20261229 'bash ~/queues/geotransolver.sh'
  ```
  Then `python3 scripts/update_results.py` on the Mac.
  Its contract test skips (exit 0) without `GNN_TEST_CASE`; done by hand on 2026-12-31 on the server's CPU: 11 passed,
  GeoTransolver on the real PhysicsNeMo.
- [ ] **G** GINO, 10 mm then 3.5 mm (phase D, code written 2026-12-31): `~/queues/gino.sh`, hub job
  `gino_20261231`, started 2026-12-31 11:37 UTC: waits for job F (pid 58509), then the contract test, and per mesh smoke → training → four evaluations (`*_gino_v1`,
  `*_fraction_gino_v1`). neuraloperator is in `lunggnn` (the env before: `~/queues/lunggnn_before_neuralop.txt`). It
  pulls by itself when its turn comes (0987355 or later: the 5 mm latent grid at 3.5 mm). Started with:
  ```bash
  hub -b gino_20261231 'bash ~/queues/gino.sh'
  ```
  Then `python3 scripts/update_results.py` on the Mac.
