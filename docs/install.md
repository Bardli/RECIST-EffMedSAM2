# Install the model environments

On Linux, use a recent [uv with PyTorch backend selection](https://docs.astral.sh/uv/guides/integration/pytorch/), Git and Python 3.10+ for the launcher. From a **fresh checkout** run one installer:

- CPU: `bash scripts/install.sh cpu`
- NVIDIA CUDA: `bash scripts/install.sh gpu` on a machine/allocation with an accessible GPU and compatible driver. uv selects the CUDA wheel; installation fails explicitly if PyTorch cannot use CUDA. The pinned SAM backend can use the CUDA toolkit for its optional extensions.

This installs Python 3.11, `.venv-sam` and `.venv-nn` inside the checkout; no activation or global package installation. It never replaces an existing environment. If these two environments already work, skip installation. To install only one environment, recover an incomplete setup, or select a particular CUDA wheel, use the manual recipe below. Do not erase another project's environment.

## Manual installation
For CUDA, choose matching PyTorch wheels for **both** target venvs from [PyTorch](https://pytorch.org/get-started/locally/); do not run the CPU wheel commands afterward. On an offline system an existing venv plus pip and the same requirements/pinned backend also works.

### SAM models — SAM / EffMedSAM2 environment (`.venv-sam`)

```bash
uv venv --python 3.11 .venv-sam

# CPU-only:
uv pip install --python .venv-sam/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
# Editable install preserves upstream EfficientTAM Hydra configs:
git clone https://github.com/Bardli/MedSAM2.git .venv-sam/src/MedSAM2
git -C .venv-sam/src/MedSAM2 checkout --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
SAM2_BUILD_CUDA=0 uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2

# Or on CUDA GPU (after installing CUDA PyTorch from pytorch.org via `uv pip install`):
# uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
# git clone https://github.com/Bardli/MedSAM2.git .venv-sam/src/MedSAM2
# git -C .venv-sam/src/MedSAM2 checkout --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
# uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2
```

### nnInteractive — nnInteractive environment (`.venv-nn`)

```bash
uv venv --python 3.11 .venv-nn

# Use --index-url https://download.pytorch.org/whl/cpu for CPU-only, or your CUDA wheel for GPU:
uv pip install --python .venv-nn/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-nn/bin/python -r requirements/nninteractive.txt
```
