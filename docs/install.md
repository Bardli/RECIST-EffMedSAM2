# Install the model environments

On Linux, use a recent [uv with PyTorch backend selection](https://docs.astral.sh/uv/guides/integration/pytorch/), Git and Python 3.10+ for the launcher. From a **fresh checkout** run one installer:

- CPU: `bash scripts/install.sh cpu`
- NVIDIA CUDA: `bash scripts/install.sh gpu` on a machine/allocation with an accessible GPU and compatible driver. uv selects the CUDA wheel; installation fails explicitly if PyTorch cannot use CUDA. The pinned SAM backend can use the CUDA toolkit for its optional extensions.

This installs Python 3.11, `.venv-sam` and `.venv-nn` inside the checkout; no activation or global package installation. It never replaces an existing environment. The installer records resolved package versions inside each environment in `installed-packages.txt`. Keep both snapshots with your run record; the requirements files specify minimum versions, not a lock. To install only one environment, recover an incomplete setup, or select a particular CUDA wheel, use the manual recipe below. Do not erase another project's environment.

## Existing SAM checkout

Run `bash scripts/prepare_sam_source.sh --check` to check the pinned [Bardli/MedSAM2](https://github.com/Bardli/MedSAM2/tree/333419e40353e55f4e4b191cb6cd3a238bd0b180) source and its CPU patch. If the patch is missing from an otherwise unchanged pinned builder, run `bash scripts/prepare_sam_source.sh --repair-cpu`, then check again. Restart any running Python session. Neither command replaces an environment or downloads weights. For another backend revision, use a fresh checkout rather than patching in place.

## Manual installation
For CUDA, choose matching PyTorch wheels for **both** target venvs from [PyTorch](https://pytorch.org/get-started/locally/); do not run the CPU wheel commands afterward. On an offline system an existing venv plus pip and the same requirements/pinned backend also works.

### SAM models — SAM / EffMedSAM2 environment (`.venv-sam`)

```bash
uv venv --python 3.11 .venv-sam

# CPU-only:
uv pip install --python .venv-sam/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
# Editable install preserves upstream EfficientTAM Hydra configs:
bash scripts/prepare_sam_source.sh
SAM2_BUILD_CUDA=0 uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2

# Or on CUDA GPU (after installing CUDA PyTorch from pytorch.org via `uv pip install`):
# uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
# bash scripts/prepare_sam_source.sh
# uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2
```

### nnInteractive 2.8.2 environment (`.venv-nn`)

The inference environment requires Python 3.11 or later. For an existing Python 3.11 environment, repeat the requirements install below and run `bash scripts/download_weights.sh` to fetch v2.0, including `inference_info.json`. Keep a separate checkout for historical v1.0 runs. The CPU and GPU profiles use the same model folder. The reported benchmark used CPU only.

The three-point protocol adds all three interactions before a single prediction. In 2.8.2 the session uses the last interaction as the prediction center and may log a multiple-interaction warning. Keep the batch protocol for comparisons with the CPU tables.

```bash
uv venv --python 3.11 .venv-nn

# Use --index-url https://download.pytorch.org/whl/cpu for CPU-only, or your CUDA wheel for GPU:
uv pip install --python .venv-nn/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-nn/bin/python -r requirements/nninteractive.txt
```
