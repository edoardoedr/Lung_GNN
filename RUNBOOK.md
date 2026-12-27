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

## 1. The generation gen_fraction_v1 (completing to 15: pool 925fde4a since 2026-12-26 11:38, ~246 runs/h, ETA ~28 Dec noon)

2820 fraction lungs (g4 / g6 / g8, `base_fraction.json`'s excludes left out), target 15 runs per lung, 12 workers,
~260-290 runs/h; breadth-first: every lung gets its next seed before any gets two more. Never under CUDA MPS (both
MPS pools hung within ~1 h, RESULTS.md "Generation throughput"). **2026-12-23 11:10 the pool died** (every worker
at once, no traceback: killed from outside) at 30634 runs, every lung 10-11, the 54 validation lungs complete.
Completing to 15 before the training (user, 2026-12-26): 11666 runs, ~42-45 h alone on the GPU; the restart below
(the new code takes the dead workers' claims over at once). If the container restarts again, the same command
resumes.

- [ ] While it runs, every few hours: runs still arriving ("last run" a few minutes ago at most), 12 workers alive.

```bash
python scripts/cache_status.py $G/cache/gen_fraction_v1 --target 15
pgrep -af "generate.worker" | wc -l                        # 12
```

If it must be restarted (a dead or hung pool; the runs done stay, the claims of dead workers are taken over;
main_generate exits 1 if it ends short of the target):

```bash
touch $(ls -td $G/cache/gen_fraction_v1/pools/*/ | head -1)stop    # the workers finish their run and stop
pkill -9 -f "eurelaps_gnn.generate.worker"                 # only if they do not stop within ~20 min (hung)
pgrep -af "main_generate|generate.worker"                 # nothing left
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/*" \
  --exclude-from configs/train/base_fraction.json --cache $G/cache --generation gen_fraction_v1 \
  --target 15 --workers 12 --device cuda --solver-cache 1 > $G/gen_fraction_v1.log 2>&1 &
```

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

- [ ] 2b Smoke test (any time: 1 epoch of 50 steps, 100 validation frames): paste the end of its log and the GPU
  memory seen during the steps; it gives s / step and the memory with the generator running.

```bash
python main_train.py --config configs/train/exp1_fraction.json \
  --set run_name=exp1_fraction_smoke optim.epochs=1 data.steps_per_epoch=50 validate.max_samples=100 \
  2>&1 | tail -n 30
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv    # in another terminal, during the steps
```

- [ ] 2c The training (100 epochs x 500 steps x 4 graphs, validation every 5 epochs on 1000 frames; epochs and
  steps may change after the smoke test's s / step):

```bash
nohup python main_train.py --config configs/train/exp1_fraction.json > $G/runs/exp1_fraction.log 2>&1 &
python scripts/train_status.py $G/runs --watch 600
```

## 3. Neural operators: Transolver (NEURAL_OPERATORS_PLAN.md, phase B and stages 0-1)

After section 0 (the code). No FEM run is started here. The smoke tests share the GPU with the generator and
exp1_fraction: their times are upper bounds.

- [ ] 3a The contract test with PhysicsNeMo (paste its lines: "checked" must list `transolver` and
  `mgn_physicsnemo`) and the timings per lung at 10 mm and 3.5 mm:

```bash
GNN_TEST_DEVICE=cuda GNN_TEST_CASE=/home/jovyan/Dataset_Lungs/HD_dataset/FEM_v3_HD/karl04 \
  GNN_TEST_DATA=/home/jovyan/Dataset_Lungs/HD_dataset/vtk_surfaces_HD/karl04 python tests/test_models.py | tail -n 9
python env/check_env.py | grep -i "transolver\|MGN\|failed"
```

- [ ] 3b exp1_luna16's frame set (reads its run folder and the cache's index, writes one file): paste the output. The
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

- [ ] 3c Smoke training (1 epoch of 50 steps, 100 validation frames), a resume, the evaluation of its checkpoint:

```bash
S="run_name=smoke_transolver data.steps_per_epoch=50 validate.every_epochs=1 validate.max_samples=100"
python main_train.py --config configs/train/exp_no_transolver_fast.json --set $S optim.epochs=1 2>&1 | tail -n 15
python main_train.py --config configs/train/exp_no_transolver_fast.json --set $S optim.epochs=2 --resume 2>&1 | tail -n 5
cat $G/runs/smoke_transolver/metrics.csv                     # step_s, gpu_peak_gb
python main_evaluate.py --config configs/evaluate/val.json \
  --set runs="[\"$G/runs/smoke_transolver\"]" name=smoke_transolver max_frames=200 | tail -n 8
```

- [ ] 3d The training, once 3a-3c are read (100 epochs x 500 steps x 16 graphs, exp1_luna16's budget):

```bash
nohup python main_train.py --config configs/train/exp_no_transolver_fast.json > $G/runs/exp_no_transolver_fast.log 2>&1 &
```

## Optional

- [ ] Why some fraction lungs failed the prepare in one variant only (hilum: a cut tree misses the lung; the
  first forward solve): the failed lungs are excluded (user, 2026-12-18), so only to understand them. The script
  is in this file's git history (section 2.4c, before 2026-12-20).
