# RECIST-EffMedSAM2

Segment 3D CT lesions from 2D RECIST prompts with **EffMedSAM2 Tiny, MedSAM2 and nnInteractive**. Run each model with its own Python command. The nnInteractive command runs its three prompt modes.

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

The three [checkpoint digests](configs/weights.sha256), downloads and default locations are unchanged.

### Folder structure

```text
RECIST-EffMedSAM2/
├── run_effmedsam2.py             # EffMedSAM2 Tiny
├── run_medsam2.py                # MedSAM2
├── run_nninteractive.py          # nnInteractive
├── configs/{cpu,gpu}/            # three model profiles per device
├── assets/                       # created by download_weights.sh
│   ├── RECIST-EffTiny-m8/
│   ├── MedSAM2-RECIST/
│   └── nninteractive_hf_models/
├── data/
│   ├── inputs/                   # one case.npz per CT; one window per folder
│   └── window_twins/             # optional historical SAM companions; advanced replay only
└── runs/{cpu,gpu}/
    └── <method>/                 # one directory per method below
        ├── predictions/<case>.npz
        ├── metrics/<case>.metrics.json
        └── results.csv
```

### Input NPZ structure

Put the original files (or symlinks) directly in `data/inputs/`, or use `-i /path/to/folder`. You do **not** need to repack a scan or duplicate its CT for the two SAM models.

| Key | Shape / type | Meaning |
|---|---|---|
| `imgs` | `(Z,Y,X)` | CT intensities. For SAM, use native HU with a named window, or pre-windowed `uint8` / float with `--window windowed`. |
| `recist` | `(Z,Y,X)`, integer | 0 is background. Each positive lesion ID marks its own axial RECIST prompt on one slice. |
| `spacing` | `(3,)`, float | Voxel spacing `[sx, sy, sz]` in mm; this is not array-axis order. |
| `gts` or `gts_hidden` | `(Z,Y,X)`, integer, optional | Ground truth for scoring. Use the same lesion IDs as the prompts. |
| `intensity_encoding`, `hu_slope`, `hu_intercept` | scalars, for tagged HU | `nifti_stored_scaled_v1`: HU = stored value × slope + intercept. Keep these together. |
| `origin`, `direction` | geometry, if present | Preserve original spatial metadata and the original EAY Final filename. Do not add artificial tags to an untagged Final file. |

### SAM window presets

The [Python dictionary](utils/windows.py) contains the three presets. **Select by name only; do not enter width or level.** One selection applies to every case in this run. No filename, histogram, or companion file can change that selection.

| `--window` | Width (HU) | Level (HU) | Use |
|---|---:|---:|---|
| `soft_tissue` **(default)** | 400 | 40 | Soft tissue, including abdomen |
| `lung` | 1500 | −600 | Lung |
| `bone` | 1800 | 400 | Bone |
| `windowed` | — | — | Already windowed: normalize only; do not apply another HU window |

If a dataset contains several windows, run each folder separately; use `--output-root` to keep its results separate. Untagged EAY Final HU retains its original byte quantization for a selected preset; tagged HU uses continuous normalization. For `windowed` use `uint8` or a finite float image already in `[0,1]` or `[0,255]`. A tagged HU CT is not a pre-windowed image.

## 3. Run the model you want

| Model | Command (from the repository root) | Profiles | Output under `runs/cpu/` or `runs/gpu/` |
|---|---|---|---|
| EffMedSAM2 Tiny | `python3 run_effmedsam2.py` | [CPU](configs/cpu/tiny.json) / [GPU](configs/gpu/tiny.json) | `EffMedSAM2/` |
| MedSAM2 | `python3 run_medsam2.py` | [CPU](configs/cpu/medsam2.json) / [GPU](configs/gpu/medsam2.json) | `MedSAM2/` |
| nnInteractive | `python3 run_nninteractive.py` | [CPU](configs/cpu/nninteractive.json) / [GPU](configs/gpu/nninteractive.json) | `nnInteractive_box/`, `nnInteractive_point/`, `nnInteractive_scribble/` |

For example, run Tiny on a folder of native lung CTs, or MedSAM2 on a folder that is **already windowed**:

```bash
python3 run_effmedsam2.py -i /path/to/lung --window lung --output-root runs_lung
python3 run_medsam2.py -i /path/to/windowed --window windowed --output-root runs_windowed
```

**nnInteractive takes native HU only** (tagged HU, or an original supported EAY Final HU file). It has no `--window` option. Its box, three-point and scribble results are written separately. CPU/GPU selection uses the selected model environment's PyTorch and visible GPU, not the system Python. A missing environment is an error. On Slurm, run inside the intended allocation.

Each table retains the native 25 columns. In each prediction NPZ, `segs` has shape `(K,Z,Y,X)`: independent binary channels can overlap. Channel `k` belongs to `instance_ids[k]`, not necessarily label `k+1`. The file also contains `prediction_status`, `spacing`, `schema_version` and `provenance_json`. Previously written outputs are never overwritten by the model runners. Use a fresh `--output-root` for another window or repeat run.

[Advanced options, exemptions and frozen cohort replay](docs/advanced.md) · [Metrics and CSV fields](docs/metrics_and_evaluation.md) · [Agent runbook](SKILL.md)

## License

This codebase is released under the **Apache-2.0** license (see [`LICENSE`](LICENSE)). Third-party pre-trained checkpoints downloaded by `scripts/download_weights.sh` retain their upstream licenses — in particular, **`nnInteractive_v1.0` is licensed under `CC BY-NC-SA 4.0`** (non-commercial), and `MedSAM2` follows its upstream release terms.

## Citation

> Manuscript / arXiv citation coming soon.

## Acknowledgments

Built upon [MedSAM2](https://github.com/bowang-lab/MedSAM2), [EfficientTAM](https://github.com/yformer/EfficientTAM), [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive), and [FLARE-Efficiency](https://github.com/medfm-flare/FLARE-Efficiency).
