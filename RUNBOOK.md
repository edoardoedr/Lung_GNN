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

## 1. The generation gen_fraction_v1 (running)

2820 fraction lungs (g4 / g6 / g8, `base_fraction.json`'s excludes left out), target 15 runs per lung, 12 workers,
~260-290 runs/h; breadth-first: every lung gets its next seed before any gets two more. Never under CUDA MPS (both
MPS pools hung within ~1 h, RESULTS.md "Generation throughput"). 2026-12-20 16:52: 13719 runs, 3-5 per lung;
10 per lung ~22 Dec evening, 15 per lung ~24 Dec.

- [ ] Every few hours: runs still arriving ("last run" a few minutes ago at most), 12 workers alive.

```bash
python scripts/cache_status.py $G/cache/gen_fraction_v1 --target 15
pgrep -af "generate.worker" | wc -l                        # 12
```

If it must be restarted (a dead or hung pool; the runs done stay, the claims of killed workers free themselves
after 3.4 h):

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

- [ ] 2a The validation runs complete (2026-12-20: 0 of 54, 5 each; 54 of 54 needed before 2c):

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

## Optional

- [ ] Why some fraction lungs failed the prepare in one variant only (hilum: a cut tree misses the lung; the
  first forward solve): the failed lungs are excluded (user, 2026-12-18), so only to understand them. The script
  is in this file's git history (section 2.4c, before 2026-12-20).
