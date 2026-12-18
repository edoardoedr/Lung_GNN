# RUNBOOK

The commands to run on the server, in order, ready to copy. What each step is for is in [NEXT.md](NEXT.md); its
results go in [results/RESULTS.md](results/RESULTS.md) (paste them to Claude). Tick a step when done.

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

- [ ] 2026-12-16: needed for phase 2 (eurelaps_lung `CollapseResidual(tet_scale=...)`, the fraction model here).

## Phase 1: IDC + LUNA16

### 1.1 End of the LUNA16 generation (ETA ~15:00 on 2026-12-16)

```bash
python scripts/cache_status.py $G/cache/gen_v1 --lungs 'luna16_*' --target 50
python scripts/prepare_status.py $G/lungs --dataset luna16
python scripts/qc_lungs.py --lungs "$G/lungs/luna16_*" --setups $G/fem_setups --csv $G/qc_luna16.csv
```

- [x] Done 2026-12-16: 33 LUNA16 lungs excluded in `configs/train/base_luna16.json` (results/RESULTS.md). Commit
      on the Mac and step 0.

### 1.2 The two trainings, at the same time (~16 h)

exp2's physics residuals (~1900 lungs mirrored, ~32 MB each) live in RAM, 256 on the GPU
(`data.residual_device_cache`): about 60-65 GB of RAM for exp2 alone. Check first (paste if `available` < ~80 GB):

```bash
free -g; cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes
```

```bash
nohup python main_train.py --config configs/train/exp1_luna16.json > $G/runs/exp1_luna16.out 2>&1 &
nohup python main_train.py --config configs/train/exp2_luna16.json > $G/runs/exp2_luna16.out 2>&1 &
python scripts/train_status.py $G/runs --watch 600
```

- [x] Both started (the first minutes: split, normaliser; `tail $G/runs/exp1_luna16.out`).
- [x] Both finished (train_status: 100 / 100). Paste train_status.

A training stopped by mistake goes on with the same command plus `--resume`.

### 1.3 Evaluation of the two runs (the same four as v2)

```bash
nohup bash -c "
python main_evaluate.py --config configs/evaluate/val.json             --set runs.0='$G/runs/exp*_luna16' name=val_luna16 &&
python main_evaluate.py --config configs/evaluate/cohort_fem.json      --set runs.0='$G/runs/exp*_luna16' name=cohort_fem_luna16 &&
python main_evaluate.py --config configs/evaluate/cohort_real.json     --set runs.0='$G/runs/exp*_luna16' name=cohort_real_luna16 &&
python main_evaluate.py --config configs/evaluate/cohort_real_fit.json --set runs.0='$G/runs/exp*_luna16' name=cohort_real_fit_luna16
" > $G/eval_luna16.log 2>&1 &
tail -f $G/eval_luna16.log
```

When it is over:

```bash
python scripts/collect_results.py --eval $G/eval --runs $G/runs \
  --names val_luna16 cohort_fem_luna16 cohort_real_luna16 cohort_real_fit_luna16 --out $G/results_luna16.csv
```

- [x] Attach `results_luna16.csv`: compared with v2 (the same validation and cohort frames). Done 2026-12-17 (RESULTS.md).

### 1.4 Surface distance GNN vs FEM (ASSD) on the cohort and on val, every run (after step 0)

The new metric `surface_distance` (in val.json and cohort_fem.json): the ASSD between the network's and the
FEM's deformed surfaces, beside the nodal error. GPU free or shared with the prepare (it is mostly CPU).

```bash
nohup bash -c "
python main_evaluate.py --config configs/evaluate/cohort_fem.json --set runs.0='$G/runs/exp*' name=cohort_fem_v3 &&
python main_evaluate.py --config configs/evaluate/val.json        --set runs.0='$G/runs/exp*' name=val_v3
" > $G/eval_v3.log 2>&1 &
tail -f $G/eval_v3.log
python scripts/collect_results.py --eval $G/eval --runs $G/runs --names cohort_fem_v3 val_v3 --out $G/results_v3.csv
```

- [ ] Attach `results_v3.csv`.

## Phase 2: the fraction model (3.5 mm + trees x100)

The lungs of phase 1 again, with eurelaps_lung's fraction model: same lung ids, other folders
(`lungs_fraction/`, `fem_setups_fraction/`, `lungs_test_fraction/`); the 10 mm data are not touched. Mostly CPU
(ct, geometry, Netgen at 3.5 mm): it can run beside the phase-1 trainings, with few workers. Needs step 0.

### 2.1 Test: one IDC patient (2 lungs)

```bash
python main_prepare.py --config configs/datasets/idc_spie_aapm_fraction.json --lungs CT-Training-BE001 --workers 2
cat $G/lungs_fraction/spie_aapm_CT-Training-BE001_left/prepare_report.json | grep -E '"(nodes|tets|model|mesh_size_mm|stiffened_tets|tet_scale_max|phi)"'
```

- [ ] Paste the console and the report lines (time per lung, nodes, tets, stiffened tets).

### 2.2 FEM throughput on those 2 lungs (a test generation, deleted afterwards)

```bash
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/spie_aapm_CT-Training-BE001_*" \
  --cache $G/cache --generation gen_fraction_test --target 10 --workers 2 --device cuda > $G/gen_fraction_test.log 2>&1 &
python scripts/cache_status.py $G/cache/gen_fraction_test --watch 300
```

- [ ] Paste cache_status at the end (runs/h, solve time, failures by q0, volume ratio p5/50/95): this decides
      the runs per lung, the q0 box of `generate_fraction.json` and whether the 3.5 mm graphs fit the GPU.

### 2.2b The fraction law calibrated on the cohort (q0 0.1-3.0, E 40-16000), same 2 lungs

The first test (fast boxes) collapsed too little (volume ratio p5/50/95 0.56/0.79/0.92). After `git pull`:

```bash
rm -rf $G/cache/gen_fraction_test
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/spie_aapm_CT-Training-BE001_*" \
  --cache $G/cache --generation gen_fraction_test2 --target 20 --workers 2 --device cuda > $G/gen_fraction_test2.log 2>&1 &
python scripts/cache_status.py $G/cache/gen_fraction_test2 --watch 300
```

- [x] Pasted (2026-12-17): 40/40 ok, but volume ratio 0.42/0.72/0.93 and J_min median 0.20 (barrier floor): the
      whole TotalSegmentator trees (31 % of the tets stiffened) block the collapse. The cohort's trees are cut at 6
      generations.

### 2.2c The trees cut at 6 generations (as the cohort's), same 2 lungs again

1. VeScan (VESCAN_develop, user): in `configs/thalweg/{spie_aapm_lung_ct_challenge,nsclc_radiogenomics,anti_pd_1_lung,luna16}_wall_2026-12_config.json`
   `clip.max_generations` 6 and only the `clip` stage true (as HD / CZ); run them (`main_thalweg.py --config ... --jobs N`).
   It rewrites `cut_centerline.vtk` / `clipped_surface.vtk` (copy the 8-generation ones first if you want them).
   The `*_fraction.json` now read `<centerlines_..._thalweg_wall_2026-12>/{patient}/final_export_<tree>/clipped_surface.vtk`.
2. After `git pull`, the test lung again from scratch, and the generation:

```bash
rm -rf $G/lungs_fraction/spie_aapm_CT-Training-BE001_* $G/fem_setups_fraction/spie_aapm_CT-Training-BE001_* $G/cache/gen_fraction_test2
python main_prepare.py --config configs/datasets/idc_spie_aapm_fraction.json --lungs CT-Training-BE001 --workers 2
grep -h '"stiffened_tets"\|"tets"' $G/lungs_fraction/spie_aapm_CT-Training-BE001_*/prepare_report.json
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/spie_aapm_CT-Training-BE001_*" \
  --cache $G/cache --generation gen_fraction_test3 --target 20 --workers 2 --device cuda > $G/gen_fraction_test3.log 2>&1 &
python scripts/cache_status.py $G/cache/gen_fraction_test3 --watch 300
```

- [x] Pasted (2026-12-17): stiffened tets 10.5 % / 8.2 % (were 31.5 %); 39/40 ok, volume ratio 0.26/0.55/0.88
      (median as the fast law), 533 runs/h with 2 workers. Next: 2.3, and compare the cohort's stiffened tets.

### 2.3 The cohort as fraction test lungs

```bash
ls /home/jovyan/Dataset_Lungs/HD_dataset/FEM_v4_vessels_HD/*/fem/setup/problem.npz | wc -l    # 12 expected
ls /home/jovyan/Dataset_Lungs/CZ_dataset/FEM_v4_vessels_CZ/*/fem/setup/problem.npz | wc -l    # 4 expected
python main_prepare.py --config configs/datasets/cohort_fraction.json --workers 4
for f in $G/lungs_test_fraction/*/prepare_report.json; do echo "$(basename $(dirname $f)) $(grep -hE '"(tets|stiffened_tets)"' $f | tr -d ' \n')"; done
```

- [ ] Paste the counts, the prepare summary (16 lungs, the setups used as they are) and the stiffened tets per
      lung (BE001 with the cut trees: 10.5 % left, 8.2 % right).

### 2.3b Tree volume in the lung: cohort against BE001 (the cut at 6 generations)

```bash
python - <<'EOF'
import glob, numpy as np
G = "/home/jovyan/Dataset_Lungs/GNN"
for f in sorted(glob.glob(G + "/lungs_test_fraction/*/static.npz") + glob.glob(G + "/lungs_fraction/*BE001*/static.npz")):
    z = np.load(f); X, T, s = z["pos"].astype(float), z["tets"], z["tet_scale"].astype(float)
    V = np.abs(np.linalg.det(np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2))) / 6
    frac = ((s - 1) / 99 * V).sum() / V.sum()
    print("%-40s lung %6.0f mL  trees %5.1f mL  %5.2f %%  mean scale %5.2f  touched %4.1f %%"
          % (f.split("/")[-2], V.sum() / 1e3, frac * V.sum() / 1e3, 100 * frac, (s * V).sum() / V.sum(), 100 * (s > 1).mean()))
EOF
```

- [x] Pasted (2026-12-17): cohort median 5.1 % (1.9-8.1 without patient_2, 0.2), BE001 cut at 6: 2.4 / 1.9 %.

### 2.3c Which cut gives the cohort's tree volume (BE001, same mesh; `scripts/tree_volume.py`, after `git pull`)

The whole TotalSegmentator trees (no VeScan needed) and the cut at 6, on BE001 left's 3.5 mm mesh:

```bash
S=/home/jovyan/Dataset_Lungs/IDC_dataset/vtk_surfaces_spie_aapm_lung_ct_challenge/CT-Training-BE001
C=/home/jovyan/Dataset_Lungs/IDC_dataset/centerlines_spie_aapm_lung_ct_challenge_thalweg_wall_2026-12/CT-Training-BE001
for side in left right; do
python scripts/tree_volume.py $G/fem_setups_fraction/spie_aapm_CT-Training-BE001_$side \
  --trees whole:$S/lung_airways.vtk,$S/lung_arteries.vtk,$S/lung_veins.vtk \
  --trees gen6:$C/final_export_airways/clipped_surface.vtk,$C/final_export_artery/clipped_surface.vtk,$C/final_export_veins/clipped_surface.vtk
done
```

Then, if the whole trees are well above 5 % and gen 6 below: VeScan's clip at 7 and 8 on BE001 only, each into a
copy of its results folder (`cp -r $C /tmp/BE001_gen7`, a config with that `results_root_dir`, `max_generations` 7,
stages clip only), and the same command with `--trees gen7:...` / `--trees gen8:...`.

- [x] Pasted (2026-12-17): BE001 whole 6.2 %, gen6 2.4 / 1.9 %. Decision (user): two variants, whole and g6.
      BUT the 2.3 cohort lungs had the wrong trees (the configs' whole `lung_<tree>.vtk`, not the fits'
      `trees_inflated_fitE_v4`): the cohort's 0.2-8 % above is of those trees. Fixed in `cohort_fraction.json`.

### 2.3d The cohort with the fits' trees (after `git pull`)

The fits' trees against the whole ones, on each cohort lung's 3.5 mm mesh (no prepare needed):

```bash
for p in karl01 karl02 karl04 karl06 karl08 karl10 karl17 karl18 karl19 karl20 karl23 karl24 patient_1 patient_2 patient_3 patient_10; do
  case $p in karl*) D=HD;; *) D=CZ;; esac
  R=/home/jovyan/Dataset_Lungs/${D}_dataset; T=$R/trees_inflated_fitE_v4/$p; S=$R/vtk_surfaces_$D/$p
  python scripts/tree_volume.py $R/FEM_v4_vessels_$D/$p \
    --trees fit:$T/airways_inflated.vtk,$T/arteries_inflated.vtk,$T/veins_inflated.vtk \
    --trees whole:$S/lung_airways.vtk,$S/lung_arteries.vtk,$S/lung_veins.vtk
done 2>&1 | grep -v Warning
```

Then the cohort lungs again with the fits' trees:

```bash
rm -rf $G/lungs_test_fraction
python main_prepare.py --config configs/datasets/cohort_fraction.json --workers 4
```

- [x] tree_volume pasted (2026-12-17): the fits' trees median 3.9 % (1.6-6.4; patient_2 0.3), 0.83 x the whole.
- [x] The cohort prepare again (2026-12-17 16:00, 16/16 ok in 1:10). Check that it took the fits' trees: the touched
      % must be tree_volume's "fit" (karl01 17.3, karl19 4.3, karl06 13.7; the whole trees gave 25.3, 6.6, 25.0):
      checked 2026-12-17: all 16 as the fits'.

```bash
for f in $G/lungs_test_fraction/*/prepare_report.json; do python -c "
import json; r=json.load(open('$f')); print('%-20s touched %5.1f %%' % ('$f'.split('/')[-2], 100*r['stiffened_tets']/r['tets']))"; done
```

### 2.3e Tree volume of each VeScan cut, on a sample of public lungs (after `git pull`)

VeScan's cuts in folders next to the g6 one: `<centerlines_..._thalweg_wall_2026-12>_g<N>/<patient>/final_export_*/clipped_surface.vtk`
(g6 = the folder without suffix; change `CUTS` and `cut_dir` if yours differ). On the 10 mm setups (`fem_setups/`:
the % depends little on the mesh), the first 20 patients of each dataset, both lungs, ~1-2 h (nohup):

```bash
CUTS="g4 g6 g8 g10 g12"; OUT=$G/tree_volume_cuts.csv; rm -f $OUT
cut_dir() { [ $2 = g6 ] && echo $1 || echo ${1}_$2; }
run() {   # gnn dataset name, surfaces root, centerlines root
  for p in $(ls $2 | head -20); do for side in left right; do
    d=$G/fem_setups/${1}_${p}_${side}; [ -f $d/fem/setup/problem.npz ] || continue
    args="--trees whole:$2/$p/lung_airways.vtk,$2/$p/lung_arteries.vtk,$2/$p/lung_veins.vtk"
    for g in $CUTS; do C=$(cut_dir $3 $g)/$p
      args="$args --trees $g:$C/final_export_airways/clipped_surface.vtk,$C/final_export_artery/clipped_surface.vtk,$C/final_export_veins/clipped_surface.vtk"
    done
    python scripts/tree_volume.py $d $args --skip-missing --csv $OUT
  done; done
}
I=/home/jovyan/Dataset_Lungs/IDC_dataset; L=/home/jovyan/Dataset_Lungs/Luna16_dataset
(
run anti_pd1  $I/vtk_surfaces_anti_pd_1_lung              $I/centerlines_anti_pd_1_lung_thalweg_wall_2026-12
run nsclc_rg  $I/vtk_surfaces_nsclc_radiogenomics         $I/centerlines_nsclc_radiogenomics_thalweg_wall_2026-12
run spie_aapm $I/vtk_surfaces_spie_aapm_lung_ct_challenge $I/centerlines_spie_aapm_lung_ct_challenge_thalweg_wall_2026-12
run luna16    $L/vtk_surfaces_Luna16                      $L/centerlines_Luna16_thalweg_wall_2026-12
) > $G/tree_volume_cuts.log 2>&1
python scripts/tree_volume.py --summary $OUT
```

- [ ] Paste the summary (and attach `tree_volume_cuts.csv`): the cuts are chosen to span the cohort's fits
      (tree % 1.6-6.4, median 3.9; fit / whole 0.83), then a `*_fraction_g<N>.json` per cut.
- [x] Pasted (2026-12-17, 113 lungs): median g4 1.35, g6 3.3, g8 4.8, g10 5.6, whole 6.2 %. Decision (user):
      g4, g6, g8; whole dropped.

### 2.4 Every training lung, three tree variants: g4, g6, g8 (lung ids `..._<side>_g4` / `_g6` / `_g8`)

```bash
rm -rf $G/lungs_fraction/spie_aapm_CT-Training-BE001_{left,right} $G/fem_setups_fraction/spie_aapm_CT-Training-BE001_{left,right}   # the test, before the variants
nohup python main_prepare.py --config configs/datasets/idc_{spie_aapm,nsclc_rg,anti_pd1}_fraction{,_g4,_g8}.json \
  configs/datasets/luna16_fraction{,_g4,_g8}.json --workers 4 > $G/prepare_fraction.log 2>&1 &
python scripts/prepare_status.py $G/lungs_fraction --watch 600
```

- [x] Pasted (2026-12-18): ok g4 971, g6 1001, g8 984 of 1026 lungs per variant; failed luna16 52 / 23 / 40,
      spie_aapm 3 / 2 / 2.

### 2.4b Why the fraction prepare failed, per variant

The same lung fails in one variant and not in another. This prints the failures by step and error, and how many
lungs fail in all three variants (the surface / mesh) or in one only (its trees).

```bash
python - "$G" <<'EOF'
import collections, csv, glob, sys
root = sys.argv[1] + "/lungs_fraction/_prepare"
fail = {}
for v in ("g4", "g6", "g8"):
    c, ids = collections.Counter(), set()
    for f in glob.glob("%s/*_%s/progress.tsv" % (root, v)):
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r["status"] == "failed":
                c[(r["step"], r["error"][:90])] += 1
                ids.add(r["lung_id"][:-len(v) - 1])
    fail[v] = ids
    print(v, len(ids), "lungs failed")
    for (step, err), n in c.most_common(8):
        print("  %4d  %-12s %s" % (n, step, err))
a, b, c = fail["g4"], fail["g6"], fail["g8"]
print("in all three:", len(a & b & c), " g4 only:", len(a - b - c), " g6 only:", len(b - a - c), " g8 only:", len(c - a - b))
print("e.g. all three:", sorted(a & b & c)[:3], " g4 only:", sorted(a - b - c)[:3])
EOF
```

- [x] Pasted (2026-12-18): geometry (surface not watertight) 11 in every variant; hilum (a cut tree does not
      intersect the lung) g4 16, g6 4, g8 4; prepare (first forward solve failed) g4 28, g6 10, g8 27. 19 lungs
      fail in all three variants, 28 in g4 only, 4 in g6 only, 13 in g8 only.

### 2.4c The hilum and solve failures: which tree, and what changes between the variants of a lung

For two g4-only lungs per step (hilum, prepare): the full error, the hilum / clamp / solve lines of their log in
each variant (the hilar ring of each tree, the hilum position, the sign check), the log's last lines in g4.

```bash
python - "$G" <<'EOF'
import csv, glob, re, sys
root = sys.argv[1] + "/lungs_fraction/_prepare"
def rows(v):
    for f in sorted(glob.glob("%s/*_%s/progress.tsv" % (root, v))):
        for r in csv.DictReader(open(f), delimiter="\t"):
            yield f.rsplit("/", 1)[0], r
def log(v, base):
    f = glob.glob("%s/*_%s/logs/lungs/%s_%s.log" % (root, v, base, v))
    return open(f[0]).read().splitlines() if f else []
ok = {v: {r["lung_id"][:-3] for _, r in rows(v) if r["status"] == "ok"} for v in ("g6", "g8")}
pat = re.compile(r"hilar ring|hilum LPS|ring centre|clamp|sign check|first forward|nodes|tets|stiffen", re.I)
for step in ("hilum", "prepare"):
    picked = [r for _, r in rows("g4") if r["status"] == "failed" and r["step"] == step
              and r["lung_id"][:-3] in ok["g6"] & ok["g8"]][:2]
    for r in picked:
        base = r["lung_id"][:-3]
        print("=" * 100, "\n%s (%s)\n%s" % (base, step, r["error"]))
        for v in ("g4", "g6", "g8"):
            print("--- %s" % v)
            for line in log(v, base):
                if pat.search(line):
                    print("   ", line[-170:])
        print("--- g4, last lines")
        for line in log("g4", base)[-12:]:
            print("   ", line[-170:])
EOF
```

- [ ] Optional (2026-12-18, user: the failed lungs are excluded, 2-5 % per variant; a failed lung has no
      static.npz, so `find_lungs` already leaves it out of the generation and the training). Paste the output
      only to understand the hilum / solve failures.
### 2.5 QC of the fraction lungs, and the generation gen_fraction_v1 (40 runs per lung, 12 workers)

The QC and the generation can run together (the QC only reads). The generation leaves out base_luna16.json's 49
lungs in each variant (`configs/train/base_fraction.json`, `--exclude-from`) and the lungs without static.npz.
~2950 lungs x 40 = ~118k runs; test3 gave ~265 runs/h per worker: with 12 workers on the one GPU ~1.5-2 days if
it scales (check the GPU memory with `nvidia-smi` in the first minutes: 12 processes share it). No training in
parallel.

```bash
python scripts/qc_lungs.py --lungs "$G/lungs_fraction/*" --setups $G/fem_setups_fraction --csv $G/qc_fraction.csv
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/*" \
  --exclude-from configs/train/base_fraction.json --cache $G/cache --generation gen_fraction_v1 \
  --target 40 --workers 12 --device cuda > $G/gen_fraction_v1.log 2>&1 &
python scripts/cache_status.py $G/cache/gen_fraction_v1 --target 40 --watch 600
```

- [x] QC pasted 2026-12-18 (`results/csv/qc_fraction.csv`, RESULTS.md "QC of the fraction lungs"): 2956 lungs, sign
  +1 everywhere; every dense + small lung is already in the 147 excludes; 2820 lungs left for gen_fraction_v1.
- [x] cache_status after 20 min (2026-12-18): **283 runs/h, ETA 408 h** (test3: 533 runs/h with 2 workers). The
  solve alone is 96 s median (test3 9 s, lungs ~1.7x larger).
- [x] 2.5b Diagnose (the generation keeps running): the GPU and CPU load, and the time of each worker between two
  runs outside the solve (solver build + I/O):

```bash
nvidia-smi
top -b -n 1 | head -25
python - "$G" <<'EOF'
import re, sys, glob, datetime as dt, statistics as st
logs = sorted(glob.glob(sys.argv[1] + "/**/generator_734ca9d1_*.log", recursive=True))
pat = re.compile(r"^(\S+ \S+) INFO .*worker (\S+): (\S+) seed (\d+) (\w+), (\d+) frames, ([\d.]+) s")
over, solve = [], []
for f in logs:
    prev = None
    for line in open(f):
        m = pat.match(line)
        if not m:
            continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        if prev is not None:
            over.append((t - prev).total_seconds() - float(m.group(7)))
            solve.append(float(m.group(7)))
        prev = t
q = lambda v: "%.0f / %.0f / %.0f" % tuple(st.quantiles(v, n=20)[i] for i in (0, 9, 18)) if len(v) > 2 else v
print(len(logs), "logs,", len(over), "runs with a previous run")
print("outside the solve [s] p5/50/95:", q(over))
print("solve [s] p5/50/95:", q(solve))
EOF
```
- [x] 2.5b pasted (2026-12-18 09:42): outside the solve only 3 / 7 / 13 s (p5/50/95): the solver build is not the
  cost. The A100 80GB (whole, no MIG) at 100 % util, 73.4 / 81.9 GB, 84 C, 214 W; each of the 12 workers at ~100 %
  of one CPU (1 thread each), the CPUs otherwise idle. The cost is the solve itself, with 12 CUDA contexts
  time-sliced on one GPU.
- [x] 2.5c Where the solve's time goes, gen_fraction_v1 (12 workers) against test3 (2 workers): the median per run
  and per assembly of the core (GPU assembly), the sparse tangent, the wall field, the barrier (host, 1 thread) and
  the linear solve (cuDSS). If the GPU parts grew ~10x per assembly, the GPU is shared: fewer workers give the same
  total, CUDA MPS or a CPU part of the pool is the way out; if the host parts grew, more threads per worker.

```bash
python - "$G" gen_fraction_v1 gen_fraction_test3 <<'EOF'
import sys, glob, json, os, numpy as np
keys = ("elapsed_s", "core_s", "csr_s", "wall_field_s", "barrier_s", "linear_s", "assemblies", "linear_solves", "newton_iters")
for gen in sys.argv[2:]:
    files = sorted(glob.glob("%s/cache/%s/runs/*/*.npz" % (sys.argv[1], gen)), key=os.path.getmtime)[-60:]
    rows = []
    for f in files:
        z = np.load(f)
        if str(z["status"]) != "ok":
            continue
        s = json.loads(str(z["solver_stats"]))
        s["nodes"] = z["U"].shape[1]
        rows.append(s)
    if not rows:
        print(gen, "no ok runs"); continue
    med = lambda k: np.median([r.get(k, np.nan) for r in rows])
    print("%s: %d ok runs, nodes median %.0f" % (gen, len(rows), med("nodes")))
    print("  per run (median):      " + "  ".join("%s %.1f" % (k, med(k)) for k in keys))
    per = lambda k: np.median([r.get(k, np.nan) / max(r.get("assemblies", 1), 1) * 1e3 for r in rows])
    perl = np.median([r.get("linear_s", np.nan) / max(r.get("linear_solves", 1), 1) * 1e3 for r in rows])
    print("  per assembly [ms]:     " + "  ".join("%s %.1f" % (k, per(k)) for k in ("core_s", "csr_s", "wall_field_s", "barrier_s"))
          + "  | per linear solve [ms] %.1f" % perl)
EOF
```

- [x] 2.5c pasted (2026-12-18): per assembly the GPU core 152 ms (test3 17.8), the cuDSS solve 484 ms per linear
  solve (32.4), the host parts small (csr 7.4, wall field 15.7 ms; 5.7 s of a 100 s run). Lungs 2.3x larger (13276
  / 5675 nodes), Newton iterations alike (98 / 92). Size alone gives ~2.3x on the assembly and ~3.5-5.5x on the
  direct solve: the rest, **~3.5-4x on both GPU parts, is the 12 workers sharing the GPU** (time-sliced contexts).
  12 workers give ~3x one worker: the GPU is the limit, not the CPUs (threads would not help).
- [x] 2.5d Stop the pool, try CUDA MPS (the workers' kernels run side by side instead of time-sliced), restart with
  a lower target (`--target` is a pool option, not part of the generation: raise it later; the generator fills the
  lungs breadth-first, so a training can start at ~10 per lung). Without the daemon (`which` finds nothing, or it
  fails to start) the same restart runs without MPS: compare the throughput with 283 runs/h.

```bash
touch $G/cache/gen_fraction_v1/pools/734ca9d1/stop     # the workers finish their run and stop (up to ~5 min)
pgrep -f "eurelaps_gnn.generate.worker" | wc -l           # 0 before going on
which nvidia-cuda-mps-control
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo "MPS on"
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/*" \
  --exclude-from configs/train/base_fraction.json --cache $G/cache --generation gen_fraction_v1 \
  --target 15 --workers 12 --device cuda > $G/gen_fraction_v1.log 2>&1 &
echo get_server_list | nvidia-cuda-mps-control              # after ~1 min: a PID = the workers go through MPS
tail -n 5 $HOME/.mps/log/control.log $HOME/.mps/log/server.log   # errors, if the line above prints nothing
python scripts/cache_status.py $G/cache/gen_fraction_v1 --target 15 --watch 600   # paste after ~20 min
# MPS off later (after the generation, before a training if wanted): echo quit | nvidia-cuda-mps-control
```

- [x] 2.5d cache_status pasted (2026-12-18, 1:55 from the first run): pool 7a436cbf (MPS, target 15) wrote 565
  runs (27-59 per worker; 698 in all, 34 solver failures, 4.9 %), then **nothing for 44 min on any worker**: a stall.
- [x] 2.5e Why the pool stopped writing: the processes, the generator's log, each worker's last lines, the GPU and
  MPS, the pool's first and last run (its throughput while it ran).

```bash
L=$G/cache/gen_fraction_v1/_generate/logs
pgrep -af "main_generate|generate.worker" | cut -c1-160
ls $G/cache/gen_fraction_v1/pools/7a436cbf/
tail -n 15 $G/gen_fraction_v1.log
for f in $L/generator_7a436cbf_*.log; do echo "== ${f##*/}"; tail -n 2 "$f" | cut -c1-220; done
for f in $L/generator_7a436cbf_*.out; do echo "== ${f##*/}"; tail -n 3 "$f" | cut -c1-220; done
grep -h " seed " $L/generator_7a436cbf_*.log | sort | sed -n '1p;$p' | cut -c1-160
grep -h " seed " $L/generator_7a436cbf_*.log | wc -l
nvidia-smi
echo get_server_list | nvidia-cuda-mps-control
tail -n 20 $HOME/.mps/log/control.log $HOME/.mps/log/server.log
```

- [x] 2.5e pasted (2026-12-18 12:01): all 13 processes alive; pool 7a436cbf (MPS) wrote 565 runs from 09:50:47
  to 11:13:57 = **~410 runs/h** (no MPS 283: +45 %); then every worker's last line is the build of its next lung's
  solver (11:03-11:14) and nothing more. **GPU memory 81.0 / 81.9 GB** (73.4 at 12 workers without MPS): full.
  Each worker kept the solvers of its last 4 lungs (`solver_cache` 4) and torch keeps freed memory cached: with
  thousands of lungs of every size the 12 processes filled the GPU and hung on the next allocation. ("Cannot find
  MPS control daemon" came from a shell without the `CUDA_MPS_*` variables: it says nothing on the daemon.)
  Fixed here: `main_generate.py --solver-cache N` (was not settable: 4), and a worker that drops a solver now
  frees its GPU memory (`gc.collect()` + `torch.cuda.empty_cache()`); `tests/test_generate.py` passes.
- [x] 2.5f Stop the hung pool, update the server's copy of the repository (`main_generate.py`,
  `eurelaps_gnn/generate/worker.py`), restart with MPS and `--solver-cache 1`. The 12 runs the workers held stay
  claimed for 3.4 h (stale after 2 x 600 s x 10 + 5 min): the others go on meanwhile.

```bash
touch $G/cache/gen_fraction_v1/pools/7a436cbf/stop
pkill -INT -f "main_generate.py --config configs/generate_fraction"
pkill -9 -f "eurelaps_gnn.generate.worker"                # hung in CUDA: the stop file cannot reach them
pgrep -af "main_generate|generate.worker"                 # nothing left
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log
echo quit | nvidia-cuda-mps-control
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv   # ~0 MiB, 0 %
# update the repository here (main_generate.py, eurelaps_gnn/generate/worker.py), then, in this same shell:
nvidia-cuda-mps-control -d && echo "MPS on"
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/*" \
  --exclude-from configs/train/base_fraction.json --cache $G/cache --generation gen_fraction_v1 \
  --target 15 --workers 12 --device cuda --solver-cache 1 > $G/gen_fraction_v1.log 2>&1 &
echo get_server_list | nvidia-cuda-mps-control              # after ~1 min: a PID
watch -n 60 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv   # memory should level off, not climb to 81 GB
python scripts/cache_status.py $G/cache/gen_fraction_v1 --target 15 --watch 600   # paste after ~1 h
```

- [x] 2.5f checked 2026-12-18 13:09 (~1 h after the restart): pool 4786d1c2 (MPS, `--solver-cache 1`) 394 runs,
  **~390 runs/h** (234 in the last 10 min: a few workers on large lungs); GPU memory 28.7 GB at 12:11, 38.0 GB at
  13:09 (the hung pool: 81 GB). 1092 runs in all, 40 solver failures (3.7 %). At ~390 runs/h: 10 per lung (28.2k
  runs) on ~20 Dec, 15 per lung ~22 Dec.
- [ ] Check every few hours: cache_status (runs still arriving) and the GPU memory (levels off below ~60 GB).

- [x] The trainings on `base_fraction.json`: section 2.6.

### 2.6 First fraction training: exp1_fraction (data loss), on the generation as it grows

The training reads the runs present at each epoch (`set_epoch` refreshes the cache), so it can start before the
target. Two things first. **The validation set** is fixed when a training starts: the validation lungs' seeds 0-9
(exp1_v1's validation patients, `split.val_from`, in their g4 / g6 / g8 variants; `splits.py` now accepts a variant
suffix on the earlier split's lung ids, `tests/test_config.py`) must be generated before, so the generator restarts
with `--val` (their seeds go first, ~60 lungs x 10 = ~600 runs, ~1.5 h). **The graph size**: ~14.7k nodes per lung
(max 58k), so `base_fraction.json` has 4 graphs per batch and `checkpoint_segments` 5 (estimates: the smoke test
measures the memory and the s / step, with the generator's ~40 GB beside it). Update the server's repository
(`eurelaps_gnn/data/splits.py`, `configs/train/base_fraction.json`, `configs/train/exp1_fraction.json`).

- [x] 2.6a-pre cache_status 2026-12-18 15:00: **the MPS pool stalled again**, last run 13:11 (~1 h after its start),
  1098 runs; GPU memory only 35.4 GB, util 100 %. Not the memory this time: twice a stall with MPS (after 85 and
  63 min), never seen without it (but the pool without MPS ran 20 min only; gen_v1 ran days without MPS). MPS is
  the suspect: dropped, back to ~280 runs/h. Look first (1 min), then restart.
- [x] 2.6a pasted (2026-12-18 ~15:40): the 12 workers alive, state R at ~100 % CPU (spinning: a CUDA call that never
  returns), each one's last line the build of its next lung's solver (12:59-13:11): hung in the first solve of a new
  lung, all within 11 min; no traceback in any .out; the MPS server log silent after the clients' connection
  (12:09). After the kill: GPU 0 MiB. **54 validation lungs** (exp1_v1's, in the variants that prepared). The old
  main_generate (658541) was still listed after the kill: `kill -9` it if `pgrep` still shows it.
- [ ] 2.6a Look at the hung workers, stop them, MPS off, the validation lungs, the generator restarted with them
  first (without MPS: a new shell, or `unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY` after the quit):

```bash
L=$G/cache/gen_fraction_v1/_generate/logs
pgrep -af "main_generate|generate.worker|main_train" | cut -c1-120
ps -o pid,stat,pcpu,etime,wchan:24 -p $(pgrep -d, -f generate.worker)       # R ~100 % = spinning, S 0 % = waiting
for f in $L/generator_4786d1c2_*.log; do tail -n 1 "$f" | cut -c1-170; done
grep -c -i "traceback\|error" $L/generator_4786d1c2_*.out
tail -n 8 $HOME/.mps/log/server.log
# stop
pkill -INT -f "main_generate.py --config configs/generate_fraction"; pkill -9 -f "eurelaps_gnn.generate.worker"
pgrep -af "main_generate|generate.worker"                 # nothing left
export CUDA_MPS_PIPE_DIRECTORY=$HOME/.mps/pipe CUDA_MPS_LOG_DIRECTORY=$HOME/.mps/log
echo quit | nvidia-cuda-mps-control
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv   # ~0 MiB, 0 %
# the validation lungs
VAL=$(python - "$G" <<'EOF'
import json, os, sys
g = sys.argv[1]
val = json.load(open(g + "/runs/exp1_v1/split.json"))["val"]
lungs = [l for l in os.listdir(g + "/lungs_fraction") if os.path.exists("%s/lungs_fraction/%s/static.npz" % (g, l))]
print(" ".join(sorted(l for l in lungs if any(l.startswith(v + "_") for v in val))))
EOF
)
echo $VAL | wc -w                                            # ~60 (exp1_v1's validation lungs x 3, minus failed prepares)
nohup python main_generate.py --config configs/generate_fraction.json --lungs "$G/lungs_fraction/*" \
  --exclude-from configs/train/base_fraction.json --cache $G/cache --generation gen_fraction_v1 \
  --target 15 --workers 12 --device cuda --solver-cache 1 --val $VAL --val-runs 10 > $G/gen_fraction_v1.log 2>&1 &
```

- [ ] 2.6b When the validation runs are done (this prints the validation lungs with fewer than 10 of seeds 0-9):

```bash
python - "$G" $VAL <<'EOF'
import os, sys
g, val = sys.argv[1], sys.argv[2:]
d = g + "/cache/gen_fraction_v1/runs/"
short = {l: sum(os.path.exists("%s%s/%d.npz" % (d, l, s)) for s in range(10)) for l in val}
short = {l: n for l, n in short.items() if n < 10}
print(len(val) - len(short), "of", len(val), "validation lungs complete;", len(short), "missing:", sorted(short.items())[:5])
EOF
```

- [ ] 2.6c Smoke test (1 epoch of 50 steps, 100 validation frames): paste the end of its log and the GPU memory
  seen during it; it gives s / step and the memory with the generator running.

```bash
python main_train.py --config configs/train/exp1_fraction.json \
  --set run_name=exp1_fraction_smoke optim.epochs=1 data.steps_per_epoch=50 validate.max_samples=100 \
  2>&1 | tail -n 30
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv    # in another terminal, during the steps
```

- [ ] 2.6d The training (100 epochs x 500 steps x 4 graphs, validation every 5 epochs on 1000 frames; the
  epochs and steps may change after the smoke test's s / step):

```bash
nohup python main_train.py --config configs/train/exp1_fraction.json > $G/runs/exp1_fraction.log 2>&1 &
python scripts/train_status.py $G/runs --watch 600
```
