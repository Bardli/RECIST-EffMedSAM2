# RECIST-EffMedSAM2

Segment 3D CT lesions from 2D RECIST prompts with **EffMedSAM2 Tiny, MedSAM2 and nnInteractive**. Run each model with its own Python command. For nnInteractive, choose a RECIST prompt mode.

## CPU benchmark · 2026-12-20

The current comparison covers 38,745 lesions from EAY131, MerlinPlus and CancerVerse.
It uses nnInteractive **2.8.2** with [v2.0 weights, fold 0](https://huggingface.co/MIC-DKFZ/nnInteractive/tree/363751c68475583a239472aa9fbcf1dc3e8b2ff7/nnInteractive_v2.0), one CPU thread, native HU and one interaction per lesion. Box, three simultaneous points and skeleton scribble were evaluated separately. The two SAM baselines are unchanged. Use `--adaptive-z` for the benchmark Tiny configuration.

When upgrading from 2.7.1, refresh the nnInteractive environment and download the new weights before running. The previous checkpoint can remain alongside v2.0. The three modes share the same checkpoint. Use Python 3.11 for the supplied installer.

## 1. Install

```bash
git clone https://github.com/Bardli/RECIST-EffMedSAM2.git
cd RECIST-EffMedSAM2
bash scripts/install.sh cpu    # or: bash scripts/install.sh gpu
```

Choose once at installation. Already installed? Verify the Tiny CPU backend with `bash scripts/prepare_sam_source.sh --check`. See [installation and single-environment setup](docs/install.md).

## 2. Download weights and place inputs

```bash
bash scripts/download_weights.sh
mkdir -p data/inputs
```

The script verifies [SHA256 checksums](configs/weights.sha256), reuses matching files and keeps a backup before replacing a mismatched file. Both repositories use the same [Tiny epoch-40 checkpoint](https://github.com/Bardli/RECIST-EffMedSAM2/releases/tag/weights-v1).

### Folder structure

```text
RECIST-EffMedSAM2/
├── data/
│   └── inputs/           # input CT files (*.npz)
├── assets/               # checkpoints
└── runs/                 # per-model predictions, metrics JSONs, plots, and results.csv
```

## 3. Run models

Tiny preserves native spacing by default. For [per-lesion Z downsampling](docs/z_resampling.md), run `python3 run_effmedsam2.py --adaptive-z --output-root runs/adaptive`. Eligible lesions use 3 mm spacing, while smaller or short crops in the same scan retain native spacing. All output masks use the original CT grid.

From the repository root, run the lines you need. All five read `data/inputs/` by default. For a comparison across all five, put native HU CTs there. The two SAM models use **one window per batch** (default: `soft_tissue`). If your SAM inputs are already windowed, use `--window windowed` instead. nnInteractive always needs native HU.

```bash
# EffMedSAM2 Tiny — soft-tissue window (the default)
python3 run_effmedsam2.py --window soft_tissue

# MedSAM2 — use the same window for a like-for-like comparison
python3 run_medsam2.py --window soft_tissue

# nnInteractive — RECIST bounding box
python3 run_nninteractive.py --prompt-mode box

# nnInteractive — three points supplied together in one interaction
python3 run_nninteractive.py --prompt-mode 3pt_25

# nnInteractive — RECIST line as a scribble
python3 run_nninteractive.py --prompt-mode line
```

To change the defaults without adding command-line flags, edit the settings at the start of the corresponding runner’s `main()`: input and output paths, plus the SAM window or nnInteractive prompt mode. Explicit command-line flags take precedence.

These three scripts contain the inference code as well as the launcher. For explicit inference settings, see [direct mode](docs/advanced.md).

Each nnInteractive command above runs **only** its named prompt. CPU/GPU is selected from the model environment and visible hardware; on Slurm, run inside the intended allocation.

### Input NPZ structure

Place the original files (or symlinks) directly in `data/inputs/`. Each NPZ contains one CT; no second copy is needed.

| Key | Shape / type | Meaning |
|---|---|---|
| `imgs` | `(Z,Y,X)` | **nnInteractive:** use raw (unwindowed) CT in Hounsfield units (HU), not a windowed image. **EffMedSAM2 Tiny / MedSAM2:** use a windowed image. If `imgs` is raw HU, the runner applies its built-in window (`soft_tissue` by default; select `lung` or `bone` with `--window`). If `imgs` is already windowed, pass `--window windowed` to avoid applying a second window. |
| `recist` | `(Z,Y,X)`, integer | 0 is background. Each positive lesion ID marks its own axial RECIST prompt on one slice. |
| `spacing` | `(3,)`, float | Voxel spacing `[sx, sy, sz]` in mm; this is not array-axis order. |
| `gts` | `(Z,Y,X)`, integer, **Optional** | Ground truth for scoring. Use the same lesion IDs as the prompts. |
| `intensity_encoding`, `hu_slope`, `hu_intercept` | scalars, **Optional as a group** | `nifti_stored_scaled_v1`: HU = stored value × slope + intercept. For this encoding, supply all three fields together. |
| `origin`, `direction` | geometry, **Optional** | Preserve original spatial metadata and the original EAY Final filename. Do not add artificial tags to an untagged Final file. |

### SAM window presets

The [Python dictionary](utils/windows.py) contains the three presets. **Select by name only; do not enter width or level.** One selection applies to every case in this run. The runner does not infer a window from the filename or HU range.

| `--window` | Width (HU) | Level (HU) | Use |
|---|---:|---:|---|
| `soft_tissue` **(default)** | 400 | 40 | Soft tissue, including abdomen |
| `lung` | 1500 | −600 | Lung |
| `bone` | 1800 | 400 | Bone |
| `windowed` | — | — | Already windowed: normalize only; do not apply another HU window |

For mixed sites, run one same-window batch at a time. Untagged EAY Final HU retains its original byte quantization for a selected preset; tagged HU uses continuous normalization. For `windowed` use `uint8` or a finite float image already in `[0,1]` or `[0,255]`. A tagged HU CT is not a pre-windowed image.

### Outputs

Each table retains the native 25 columns. In each prediction NPZ, `segs` has shape `(K,Z,Y,X)`: independent binary channels can overlap. Channel `k` belongs to `instance_ids[k]`, not necessarily label `k+1`. The file also contains `prediction_status`, `spacing`, `schema_version` and `provenance_json`. Previously written outputs are never overwritten by the model runners. Use a fresh `--output-root` for another window or repeat run.

[Advanced options, exemptions and frozen cohort replay](docs/advanced.md) · [Metrics and CSV fields](docs/metrics_and_evaluation.md) · [Agent runbook](SKILL.md)

## License

This codebase is released under the **Apache-2.0** license (see [`LICENSE`](LICENSE)). Third-party pre-trained checkpoints downloaded by `scripts/download_weights.sh` retain their upstream licenses — in particular, **`nnInteractive_v2.0` is licensed under `CC BY-NC-SA 4.0`** (non-commercial), and `MedSAM2` follows its upstream release terms.

## Citation

> Manuscript / arXiv citation coming soon.

## Acknowledgments

Built upon [MedSAM2](https://github.com/bowang-lab/MedSAM2), [EfficientTAM](https://github.com/yformer/EfficientTAM), [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive), and [FLARE-Efficiency](https://github.com/medfm-flare/FLARE-Efficiency).
