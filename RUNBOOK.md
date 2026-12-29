# RUNBOOK

The commands to run on the server next, in order, ready to copy. What each step is for is in [NEXT.md](NEXT.md); its
results go in [results/RESULTS.md](results/RESULTS.md) (paste them to Claude). Tick a step when done; a finished
section leaves this file once its results are in RESULTS.md (the earlier steps: git history of this file).

Every terminal starts with:

```bash
cd ~/Lung_project/Lung_GNN && conda activate lunggnn
G=/home/jovyan/Dataset_Lungs/GNN
```

Long commands run under `nohup ... &` (they survive a closed terminal); `tail -f` the log, Ctrl-C stops only the
`tail`. To stop a chain started with `nohup bash -c "..."`: `kill -TERM -- -<PID>` (the PID printed by `&`).

## 0. Update the code (after each commit on the Mac)

Both repositories: the GNN, and lung_collapse (eurelaps_lung, installed editable: a pull is enough).

```bash
git -C ~/Lung_project/Lung_GNN pull
git -C ~/Lung_project/lung_collapse pull
```

## 1. The generation gen_fraction_v1: done

Finished 2026-12-28 04:31:58 UTC: 42300 runs = 2820 lungs x 15, 1605 solver failures (RESULTS.md "Generation
throughput"). The restart command is in this file's git history.

## 2. First fraction training: exp1_fraction (data loss)

The training reads the runs present at each epoch, so it starts before the target. **The validation set** is fixed
when a training starts: seeds 0-9 of the 54 validation lungs (exp1_v1's validation patients, `split.val_from`, in
the variants that prepared) must exist first: every lung at 10 runs (~22 Dec evening). **The graph size**: ~14.7k
nodes per lung (max 58k): `base_fraction.json` has 4 graphs per batch and `checkpoint_segments` 5, estimates that
the smoke test checks (memory, s / step, with the generator beside it).

**Queued (2026-12-27 22:28 UTC)**: the hub job `exp1_fraction_queue_20261227b` waits for main_generate (pid 1924)
and its workers to end, then `git pull --ff-only`, 2b (the smoke test, its metrics.csv in the job's log), and 2c only
if the smoke test exits 0 (log `$G/runs/exp1_fraction.log`). Status: `hub -s exp1_fraction_queue_20261227b`; the
server commit used is printed in the job's log. 2c with the default 100 x 500: adjust from the smoke test's s / step
by stopping it and resuming with `--set` if needed.

The validation lungs (in each new shell, before 2a):

```bash
VAL=$(python - "$G" <<'EOF'
import json, os, sys
g = sys.argv[1]
val = json.load(open(g + "/runs/exp1_v1/split.json"))["val"]
lungs = [l for l in os.listdir(g + "/lungs_fraction") if os.path.exists("%s/lungs_fraction/%s/static.npz" % (g, l))]
print(" ".join(sorted(l for l in lungs if any(l.startswith(v + "_") for v in val))))
EOF
)
echo $VAL | wc -w                                            # 54
```

- [x] 2a The validation runs complete (2026-12-26: 54 of 54):

```bash
python - "$G" $VAL <<'EOF'
import os, sys
g, val = sys.argv[1], sys.argv[2:]
d = g + "/cache/gen_fraction_v1/runs/"
short = {l: sum(os.path.exists("%s%s/%06d.npz" % (d, l, s)) for s in range(10)) for l in val}
short = {l: n for l, n in short.items() if n < 10}
print(len(val) - len(short), "of", len(val), "validation lungs complete;", len(short), "missing:", sorted(short.items())[:5])
EOF
```

- [x] 2b (2026-12-28 04:33 UTC, commit 49715ca: 1.06 s / step, peak 28.75 GB; RESULTS.md "exp1_fraction") Smoke test (any time: 1 epoch of 50 steps, 100 validation frames): paste the end of its log and the GPU
  memory seen during the steps; it gives s / step and the memory with the generator running.

```bash
python main_train.py --config configs/train/exp1_fraction.json \
  --set run_name=exp1_fraction_smoke optim.epochs=1 data.steps_per_epoch=50 validate.max_samples=100 \
  2>&1 | tail -n 30
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv    # in another terminal, during the steps
```

- [x] 2c Done 2026-12-28 21:45 UTC (hub job `exp1_fraction_queue_20261227b`, commit 49715ca; val 3.20 mm, p95 7.58;
  evaluation `val_fraction_v1` 21:47 UTC: half the frames with inverted tets, RESULTS.md "exp1_fraction"). The training (100 epochs x 500 steps x 4 graphs, validation every 5 epochs on 1000 frames; epochs and
  steps may change after the smoke test's s / step):

```bash
nohup python main_train.py --config configs/train/exp1_fraction.json > $G/runs/exp1_fraction.log 2>&1 &
python scripts/train_status.py $G/runs --watch 600
```

- [ ] 2d **Stopped at the gate** 2026-12-29 01:54 UTC (commit 0b3bd7a): smoke step_s 3.78 > 3.0 (~55 h for 100 x 500),
  training not started; the user decides (RESULTS.md "exp2_fraction"). exp2_fraction (data + physics, `configs/train/exp2_fraction.json`: exp2_luna16's loss, residuals bounded
  256 in RAM / 64 on the GPU). **Queued (2026-12-28 17:19 UTC)**: the hub job `exp2_fraction_queue_20261228b` waits
  for section 3's job (pid 21777) and every training / evaluation to end, then `git pull --ff-only` (the config must
  be pushed by then), a smoke test with the physics weight forced to 0.1 (at epoch 0 the ramp is 0 and the term is
  not computed), and the training (100 x 500, log `$G/runs/exp2_fraction.log`) only if the smoke's step_s <= 3.0 s.
  By hand:

```bash
python main_train.py --config configs/train/exp2_fraction.json --set run_name=exp2_fraction_smoke optim.epochs=1 \
  data.steps_per_epoch=50 validate.max_samples=100 loss.terms.1.weight=0.1 2>&1 | tail -n 30
nohup python main_train.py --config configs/train/exp2_fraction.json > $G/runs/exp2_fraction.log 2>&1 &
```

## 3. Neural operators: Transolver (NEURAL_OPERATORS_PLAN.md, phase B and stages 0-1)

**Queued (2026-12-28 17:15 UTC, commit 49715ca)**: the hub job `queue_eval_transolver_20261228` waits for
exp1_fraction (main_train pid 20102), then the evaluation of exp1_fraction on its validation frames
(`val.json`, name `val_fraction_v1`, log `$G/eval/val_fraction_v1.log`), then 3a, 3b, 3c below as written, and 3d
only if 3b and 3c exit 0. Each step's tail is in the job's log: `hub -s queue_eval_transolver_20261228`.

After section 0 (the code). No FEM run is started here. The smoke tests share the GPU with the generator and
exp1_fraction: their times are upper bounds.

- [x] 3a (2026-12-28 22:01 UTC: 7 passed, transolver checked) The contract test with PhysicsNeMo (paste its lines: "checked" must list `transolver` and
  `mgn_physicsnemo`) and the timings per lung at 10 mm and 3.5 mm:

```bash
GNN_TEST_DEVICE=cuda GNN_TEST_CASE=/home/jovyan/Dataset_Lungs/HD_dataset/FEM_v3_HD/karl04 \
  GNN_TEST_DATA=/home/jovyan/Dataset_Lungs/HD_dataset/vtk_surfaces_HD/karl04 python tests/test_models.py | tail -n 9
python env/check_env.py | grep -i "transolver\|MGN\|failed"
```

- [x] 3b (2026-12-28 22:02 UTC: e8881fa945, 2.27 mm) exp1_luna16's frame set (reads its run folder and the cache's index, writes one file): paste the output. The
  validation signature must be the one of its evaluations, `e8881fa945`; "during the training" and "since" say
  whether the cache grew.

```bash
python scripts/freeze_frames.py $G/runs/exp1_luna16 --out $G/frames/exp1_luna16.json
```

  Then the existing MeshGraphNet on that set (forward passes only, a new evaluation name): it must give its published
  2.27 mm on 1800 frames, i.e. the old checkpoints and frames are read as before.

```bash
python main_evaluate.py --config configs/evaluate/val.json --set runs="[\"$G/runs/exp1_luna16\"]" \
  name=val_frames_check frames=$G/frames/exp1_luna16.json | tail -n 8
```

- [x] 3c (2026-12-28 22:04 UTC: step_s 0.28, resume ok) Smoke training (1 epoch of 50 steps, 100 validation frames), a resume, the evaluation of its checkpoint:

```bash
S="run_name=smoke_transolver data.steps_per_epoch=50 validate.every_epochs=1 validate.max_samples=100"
python main_train.py --config configs/train/exp_no_transolver_fast.json --set $S optim.epochs=1 2>&1 | tail -n 15
python main_train.py --config configs/train/exp_no_transolver_fast.json --set $S optim.epochs=2 --resume 2>&1 | tail -n 5
cat $G/runs/smoke_transolver/metrics.csv                     # step_s, gpu_peak_gb
python main_evaluate.py --config configs/evaluate/val.json \
  --set runs="[\"$G/runs/smoke_transolver\"]" name=smoke_transolver max_frames=200 | tail -n 8
```

- [x] 3d (2026-12-29 01:44 UTC: val 1.93 mm, p95 4.23, 2.2 min / epoch; RESULTS.md "Transolver") The training, once 3a-3c are read (100 epochs x 500 steps x 16 graphs, exp1_luna16's budget):

```bash
nohup python main_train.py --config configs/train/exp_no_transolver_fast.json > $G/runs/exp_no_transolver_fast.log 2>&1 &
```

## 4. Test set of the fraction model, Transolver at 3.5 mm, exp2_fraction (user, 2026-12-29)

One hub job, `queue_fraction_test_20261229` (script `~/queues/queue_fraction_test_20261229.sh`; each step's tail in
`hub -s queue_fraction_test_20261229`, each evaluation's log in `$G/eval/<name>.log`). 4a-4b run at the server's
commit 0b3bd7a; then it pulls (every 10 min for 12 h) until the fraction prediction and the new configs are pushed.
The fraction test set, as the 10 mm final table: against the FEM on runs of the training law (4b, then
`cohort_fem_fraction`), and against the real lungs at the FEM fraction fits' loads (`FEM_v4_vessels_{HD,CZ}`, already
there: `fitE_frac100` 16 / 16, `loo_frac100b` 14 / 16, no karl10, patient_2). The real-lung evaluations write the
predictions into each patient's `output_dir/runs/gnn_<name>_<run>/` (as at 10 mm).

- [ ] 4a exp_no_transolver_fast (10 mm) through `main_evaluate`: `val` (`val_transolver_v1`), `cohort_fem`
  (`cohort_fem_transolver_v1`), `cohort_real_fit` (`cohort_real_fit_transolver_v1`), `cohort_real`
  (`cohort_real_transolver_v1`).
- [ ] 4b The fraction test runs: 16 cohort lungs (`lungs_test_fraction`) x 20 runs, the fraction law (~1-2 h):

```bash
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_test_fraction/*" \
  --cache $G/cache_test --generation gen_cohort_fraction_v1 --target 20 --workers 12 --device cuda \
  --solver-cache 1 > $G/gen_cohort_fraction_v1.log 2>&1 &
python scripts/cache_status.py $G/cache_test/gen_cohort_fraction_v1
```

- [ ] 4c exp1_fraction on the test set: `cohort_fem_fraction` (`cohort_fem_fraction_v1`), `cohort_real_fit_fraction`
  (`cohort_real_fit_fraction_v1`), `cohort_real_fraction` (`cohort_real_fraction_v1`), e.g.
  `python main_evaluate.py --config configs/evaluate/cohort_real_fit_fraction.json --set runs='["'$G'/runs/exp1_fraction"]'`.
- [ ] 4d Transolver fraction (`configs/train/exp_no_transolver_fraction.json`): smoke (1 x 50 steps), then the training
  (100 x 500 x 4, exp1_fraction's budget and frames) if the smoke exits 0 and step_s <= 3.0.
- [ ] 4e exp2_fraction, full length (100 x 500, ~55 h at 3.78 s / step; the user, 2026-12-29), no gate.
- [ ] 4f `val` on both new runs (`val_fraction_v2`); `cohort_fem_fraction`, `cohort_real_fit_fraction`,
  `cohort_real_fraction` on every exp*_fraction (names `..._v2`). Then `collect_results.py` → `results/csv/`.

## Optional

- [ ] Why some fraction lungs failed the prepare in one variant only (hilum: a cut tree misses the lung; the
  first forward solve): the failed lungs are excluded (user, 2026-12-18), so only to understand them. The script
  is in this file's git history (section 2.4c, before 2026-12-20).
