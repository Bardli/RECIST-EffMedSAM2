# RECIST-EffMedSAM2

Segment 3D CT lesions from 2D RECIST prompts with **EffMedSAM2 Tiny, MedSAM2 and nnInteractive**. One command runs the three models. nnInteractive has three prompt modes, so a complete run produces five result tables.

## 1. Install

```bash
git clone https://github.com/Bardli/RECIST-EffMedSAM2.git
cd RECIST-EffMedSAM2
bash scripts/install.sh cpu    # or: bash scripts/install.sh gpu
```

Choose once at installation. Already have the working `.venv-sam` and `.venv-nn`? Skip the install step. See [installation and single-environment setup](docs/install.md).

## 2. Download weights and place inputs

```bash
bash scripts/download_weights.sh
mkdir -p data/inputs
```

The download command, the three weight sources, and their [SHA256 checks](configs/weights.sha256) are unchanged. Put each original case `.npz` directly in `data/inputs/` (or symlink it). Keep the original filename. An input contains `imgs` and `recist` in `(Z,Y,X)`, `spacing` in `[sx,sy,sz]` mm, and optionally `gts` for scoring. **Use native CT for a three-model run. No duplicate windowed CT is required.**

## 3. Run and find results

```bash
python3 run.py
```

No activation, config path, GPU index, window argument or output argument. The launcher checks **each model environment's** PyTorch: a CUDA build with a usable, visible NVIDIA GPU selects the GPU profile; otherwise the CPU profile. It prints the reason, selected configs and output directories before inference. A missing or broken environment is an error, not an implicit CPU fallback. On Slurm, run inside the intended allocation.

| Model | CPU config | GPU config | Result directories under `runs/cpu/` or `runs/gpu/` |
|---|---|---|---|
| EffMedSAM2 Tiny | [Tiny · CPU](configs/cpu/tiny.json) | [Tiny · GPU](configs/gpu/tiny.json) | `EffMedSAM2/` |
| MedSAM2 | [MedSAM2 · CPU](configs/cpu/medsam2.json) | [MedSAM2 · GPU](configs/gpu/medsam2.json) | `MedSAM2/` |
| nnInteractive | [nnInteractive · CPU](configs/cpu/nninteractive.json) | [nnInteractive · GPU](configs/gpu/nninteractive.json) | `nnInteractive_box/`, `nnInteractive_point/`, `nnInteractive_scribble/` |

Each directory contains `results.csv` (25 native columns), predictions, and per-case metrics. The launcher does not overwrite a nonempty result directory. To start fresh, archive the old directory first. To run just one family, use `python3 run.py tiny`, `python3 run.py medsam2`, or `python3 run.py nninteractive`. CPU Tiny uses sparse label I/O and low-memory inference; all profiles retain cold starts.

**When is the CT windowed?** Tiny and MedSAM2 use the original EAY131 Final filename and input layout: lung L−600/W1500, bone L400/W1800, other recognized sites L40/W400. Other tagged HU inputs use the release L40/W400 path. Supported pre-windowed SAM inputs are normalized, **not windowed again**. A matching legacy window twin still takes precedence. The numeric range does not identify anatomical site. nnInteractive gets native HU without a SAM window; the quickstart rejects windowed-only inputs for nnInteractive. If you only have a SAM image, select a SAM model.

[Advanced options, exemptions and frozen cohort replay](docs/advanced.md) · [Metrics and CSV fields](docs/metrics_and_evaluation.md) · [Agent runbook](SKILL.md)

## License

This codebase is released under the **Apache-2.0** license (see [`LICENSE`](LICENSE)). Third-party pre-trained checkpoints downloaded by `scripts/download_weights.sh` retain their upstream licenses — in particular, **`nnInteractive_v1.0` is licensed under `CC BY-NC-SA 4.0`** (non-commercial), and `MedSAM2` follows its upstream release terms.

## Citation

> Manuscript / arXiv citation coming soon.

## Acknowledgments

Built upon [MedSAM2](https://github.com/bowang-lab/MedSAM2), [EfficientTAM](https://github.com/yformer/EfficientTAM), [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive), and [FLARE-Efficiency](https://github.com/medfm-flare/FLARE-Efficiency).
