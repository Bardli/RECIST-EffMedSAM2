#!/usr/bin/env bash
# Install inference dependencies in a fresh Linux checkout. Never replace an existing venv.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$#:${1:-}" in
  1:cpu) backend=cpu; build_cuda=0 ;;
  1:gpu) backend=auto; build_cuda=1 ;;
  *) echo "Usage: bash scripts/install.sh cpu|gpu" >&2; exit 2 ;;
esac
for envdir in .venv-sam .venv-nn; do
  if [[ -e "$envdir" || -L "$envdir" ]]; then
    echo "$envdir already exists; not changing it. For an existing setup see docs/install.md." >&2
    exit 1
  fi
done
for runtime in sam nn; do
  envdir=".venv-$runtime"
  py="$envdir/bin/python"
  uv venv --python 3.11 "$envdir"
  if [[ "$backend" == cpu ]]; then
    uv pip install --python "$py" torch torchvision --index-url https://download.pytorch.org/whl/cpu
  else
    uv pip install --python "$py" torch torchvision --torch-backend=auto
  fi
  req=sam; if [[ "$runtime" == nn ]]; then req=nninteractive; fi
  uv pip install --python "$py" -r "requirements/$req.txt"
  if [[ "$runtime" == sam ]]; then
    src="$envdir/src/MedSAM2"
    git clone -q https://github.com/Bardli/MedSAM2.git "$src"
    git -C "$src" checkout -q --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
    SAM2_BUILD_CUDA="$build_cuda" uv pip install --python "$py" --no-build-isolation -e "$src"
  fi
  "$py" - "$1" <<'PY'
import sys
import torch, torchvision
if sys.argv[1] == "gpu" and not (torch.version.cuda and torch.cuda.is_available()):
    sys.exit("GPU install requested, but CUDA is unavailable. Check the driver, wheel and GPU allocation.")
if sys.argv[1] == "cpu" and (torch.version.cuda or torch.version.hip):
    sys.exit("CPU install requested but the installed PyTorch is not a CPU wheel.")
print(sys.executable, torch.__version__)
PY
done
mkdir -p data/inputs
echo "Environments ready. Next: bash scripts/download_weights.sh"
