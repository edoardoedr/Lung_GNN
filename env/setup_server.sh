#!/usr/bin/env bash
# The training env on the server: conda env + torch (CUDA wheels) + PhysicsNeMo 2.3.0 + PyG (torch_geometric,
# torch_scatter) + eurelaps_lung[server] (editable, from the lung_collapse clone) + eurelaps_gnn (editable).
#
#   bash env/setup_server.sh [--name lunggnn] [--lung-collapse /home/jovyan/Lung_project/lung_collapse]
#                            [--cuda cu129|cu130] [--torch 2.13.*] [--force]
#
# Then: conda activate lunggnn && python env/check_env.py && python tests/test_models.py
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

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$NAME"; then
  if [ $FORCE = 1 ]; then conda env remove -y -n "$NAME"; else
    echo "env $NAME exists: --force to rebuild it, or --name another"; exit 1; fi
fi
conda env create -n "$NAME" -f "$HERE/env/environment.yml"
conda activate "$NAME"
python -m pip install -U pip

# 1. torch from the PyTorch index; then pinned so that nothing below replaces it with another build
python -m pip install "torch==$TORCH" --index-url "https://download.pytorch.org/whl/$CUDA"
TV=$(python -c "import torch; print(torch.__version__.split('+')[0])")
PIN=$(mktemp); echo "torch==$(python -c 'import torch; print(torch.__version__)')" > "$PIN"
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch sees no GPU"
print("torch", torch.__version__, "CUDA", torch.version.cuda, torch.cuda.get_device_name(0))
EOF

# 2. torch_scatter: the PyG wheel of this torch / CUDA if there is one, else built for the CPU only (sum / mean,
#    the only reductions MeshGraphNet uses, are plain torch scatter_add_ there and run on the GPU as well)
if ! python -m pip install torch_scatter -c "$PIN" -f "https://data.pyg.org/whl/torch-${TV}+${CUDA}.html" --only-binary torch_scatter; then
  echo "== no torch_scatter wheel for torch $TV $CUDA: building it (CPU kernels)"
  FORCE_ONLY_CPU=1 python -m pip install torch_scatter -c "$PIN" --no-build-isolation --no-binary torch_scatter
fi

# 3. PhysicsNeMo and PyG (pure Python); torch stays the one above
python -m pip install "nvidia-physicsnemo==2.3.0" "torch_geometric>=2.8" -c "$PIN"

# 4. the FEM (editable: the GNN follows the clone), then the GNN without its dependencies: they are all in by
#    now, and its pin eurelaps-lung @ git tag would replace the editable clone (or fail while the tag is missing)
python -m pip install -e "$LC[server]" -c "$PIN"
python -m pip install -e "$HERE" --no-deps
python -m pip install pytest -c "$PIN"

python -m pip check || echo "(pip check: see above)"
echo "== done: conda activate $NAME && python $HERE/env/check_env.py && python $HERE/tests/test_models.py"
