#!/usr/bin/env bash
# The training env on the server: conda env + torch (CUDA wheels) + PhysicsNeMo 2.3.0 + PyG (torch_geometric,
# torch_scatter) + neuraloperator + eurelaps_lung[server] (editable, from the lung_collapse clone) + eurelaps_gnn (editable).
#
#   bash env/setup_server.sh [--name lunggnn] [--lung-collapse /home/jovyan/Lung_project/lung_collapse]
#                            [--cuda cu129|cu130] [--torch 2.13.*] [--force]
#
# It ends with env/check_env.py; everything goes to env/setup_<name>.log, and a failure names the step and line.
# Then: conda activate lunggnn && python tests/test_models.py
set -euo pipefail

NAME=lunggnn
LC=/home/jovyan/Lung_project/lung_collapse
CUDA=""
TORCH="2.13.*"          # PhysicsNeMo 2.3.0: torch >= 2.13 ("use PyTorch 2.13's CUDA 12.9 wheels for CUDA 12")
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME=$2; shift 2 ;;
    --lung-collapse) LC=$2; shift 2 ;;
    --cuda) CUDA=$2; shift 2 ;;
    --torch) TORCH=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
done
HERE=$(cd "$(dirname "$0")/.." && pwd)

LOG="$HERE/env/setup_$NAME.log"
exec > >(tee "$LOG") 2>&1
trap 'echo; echo "== FAILED at line $LINENO: $BASH_COMMAND"; echo "== log: $LOG"' ERR
step() { echo; echo "== [$1] $2"; }

[ -f "$LC/pyproject.toml" ] || { echo "no lung_collapse clone at $LC (--lung-collapse)"; exit 1; }

# CUDA wheels: cu129 (PhysicsNeMo's choice for CUDA 12). The wheels carry their CUDA runtime; CUDA's minor
# version compatibility runs any 12.x on a driver >= 525 (A100: the wheels hold sm_80 code, no PTX JIT needed).
# cu130 needs a driver >= 580.
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1 || echo 0)
if [ -z "$CUDA" ]; then CUDA=cu129; fi
case "$CUDA" in
  cu12*) MIN=525 ;;
  cu13*) MIN=580 ;;
  *) MIN=0 ;;
esac
if [ "$DRV" -lt "$MIN" ]; then
  echo "NVIDIA driver $DRV: $CUDA wheels need >= $MIN; give --cuda / --torch"; exit 1
fi
echo "== env $NAME, torch $TORCH $CUDA, lung_collapse $LC"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# conda only creates the env; no `conda activate` in this script (its hooks break under set -u, which is where the
# first version stopped): the env's python is called directly
step 0 "conda env $NAME"
if conda env list | awk '{print $1}' | grep -qx "$NAME"; then
  if [ $FORCE = 1 ]; then conda env remove -y -n "$NAME"; else
    echo "env $NAME exists: --force to rebuild it, or --name another"; exit 1; fi
fi
conda env create -n "$NAME" -f "$HERE/env/environment.yml"
PREFIX=$(conda env list | awk -v n="$NAME" '$1 == n {print $NF}')
PY="$PREFIX/bin/python"
[ -x "$PY" ] || { echo "no python in '$PREFIX'"; exit 1; }
echo "python: $PY"
"$PY" -m pip install -U pip

# torchvision too, from the same index: PhysicsNeMo imports timm, timm imports torchvision, and a PyPI torchvision
# is built for another CUDA than this torch ("operator torchvision::nms does not exist", 2026-12-13)
step 1 "torch $TORCH + torchvision ($CUDA wheels), then pinned so that nothing below replaces them"
"$PY" -m pip install "torch==$TORCH" torchvision --index-url "https://download.pytorch.org/whl/$CUDA"
TV=$("$PY" -c "import torch; print(torch.__version__.split('+')[0])")
PIN=$(mktemp)
"$PY" -c "import torch, torchvision; print('torch==%s\ntorchvision==%s' % (torch.__version__, torchvision.__version__))" > "$PIN"
cat "$PIN"
"$PY" -c "
import torch
assert torch.cuda.is_available(), 'torch sees no GPU'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))
import torchvision
torchvision.ops.nms(torch.zeros(1, 4, device='cuda'), torch.ones(1, device='cuda'), 0.5)
print('torchvision', torchvision.__version__, 'ops on cuda: ok')"

# torch_scatter: the PyG wheel of this torch / CUDA if there is one, else built for the CPU only (sum / mean, the
# only reductions MeshGraphNet uses, are plain torch scatter_add_ there and run on the GPU as well)
step 2 "torch_scatter"
if ! "$PY" -m pip install torch_scatter -c "$PIN" -f "https://data.pyg.org/whl/torch-${TV}+${CUDA}.html" \
     --only-binary torch_scatter; then
  echo "== no torch_scatter wheel for torch $TV $CUDA: building it (CPU kernels)"
  FORCE_ONLY_CPU=1 "$PY" -m pip install torch_scatter -c "$PIN" --no-build-isolation --no-binary torch_scatter
fi

step 3 "PhysicsNeMo 2.3.0 and torch_geometric"
"$PY" -m pip install "nvidia-physicsnemo==2.3.0" "torch_geometric>=2.8" -c "$PIN"

# GINO's layers (models/gino.py). --no-deps: neuraloperator asks for wandb, zencfg, ... (its training scripts), which
# importing the models does not need; what it does need besides these four (h5py, matplotlib) must be in the env
step "3b" "neuraloperator 2.0.0"
"$PY" -m pip install --no-deps neuraloperator==2.0.0 tensorly==0.10.0 tensorly-torch==0.5.0 opt_einsum==3.4.0
"$PY" -m pip install h5py matplotlib -c "$PIN"
"$PY" -c "from neuralop.models import GINO"

# the FEM (editable: the GNN follows the clone), then the GNN without its dependencies: they are all in by now, and
# its pin eurelaps-lung @ git tag would replace the editable clone
step 4 "eurelaps_lung[server] (editable, $LC) and eurelaps_gnn (editable)"
"$PY" -m pip install -e "$LC[server]" -c "$PIN"
"$PY" -m pip install -e "$HERE" --no-deps
"$PY" -m pip install pytest -c "$PIN"
"$PY" -m pip check || echo "(pip check failed: pip crashes on the itk wheel tag, harmless; else see above)"

# Warp from PyPI is built for CUDA 13: with a CUDA 12 driver it warns and runs on the CPU only. Not used here: in
# eurelaps_lung it is only the optional solver.core "warp" (we use "torch"); PhysicsNeMo's MeshGraphNet does not
# need it.
step 5 "check"
"$PY" "$HERE/env/check_env.py"
echo
echo "== done (log: $LOG). Now: conda activate $NAME"
