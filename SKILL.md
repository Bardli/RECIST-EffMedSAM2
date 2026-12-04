---
name: reproduce-recist-benchmark
description: >-
  End-to-end reproduction runbook and strict execution policy for
  RECIST-EffMedSAM2. Use when an agent is asked to set up uv environments, download
  and verify weights, validate HU and normalized/windowed CT NPZs, run standalone
  per-model Python inference scripts, merge model CSVs, or audit efficiency outputs.
---

# Reproducing RECIST-EffMedSAM2 Experiments

For a normal release run, follow the [three-step README](README.md): keep the original CT NPZs in `data/inputs/`, download weights, then run `python3 run_effmedsam2.py`, `python3 run_medsam2.py` or `python3 run_nninteractive.py --prompt-mode box` (use `3pt_25` for three points or `line` for the scribble). Read the default input folder without asking for an input path or duplicate CT. For SAM select one named window per folder (default `soft_tissue`, or `lung`, `bone`, `windowed`); do not ask for numeric WW/WL. nnInteractive uses native HU. Device and output paths are automatic. The [CPU](configs/cpu/) and [GPU](configs/gpu/) profiles describe the three families. Do not substitute the quickstart for a manifest-bound paper replay.

For advanced benchmark reproduction only, follow **Part A** sequentially to reproduce experiments from a clean clone, while enforcing every invariant in **Part B**.

---

## Part A — End-to-End Reproduction Runbook

### Step 0: Confirm Inputs Once
Ask the user once **only** for details they have not already specified:
1. **Input NPZ directory:** Use `data/inputs/` by default. Only ask about another location or recursive discovery for a nonstandard replay.
2. **Execution device:** `cpu` (default) or `cuda` with explicit `--gpu-index N`.
3. **Models to run:** any subset or all of `infer_effmedsam2.py`, `infer_medsam2.py`, and `infer_nninteractive.py` (`--prompt-mode box | 3pt_25 | line`).
4. **Postprocessing:** for `infer_effmedsam2.py`, `--postprocess moving_centroid` (default) or `none`. For Tiny use `--exempt-ids` only with one explicit NPZ file, or `--exempt-manifest` for hash-bound case-local exemptions. See [advanced options](docs/advanced.md); do not reuse numeric IDs across cases.
5. **Rollout gate:** confirm stopping after a **1-case smoke test (`--limit 1`)** for review before running the full cohort (default), unless the user explicitly asks for an unattended full run.

For lymph nodes, follow the [nodal prompt guide](docs/nodal_prompts.md) before the smoke test. For verified short-axis lesions, use `infer_nodal.py tiny|medsam2` with the case- and window-hash-bound manifest in that guide. Use a fresh output directory per case/model/device. Do not infer eligibility from anatomy, reuse a clipping-exemption list, rewrite inputs, or change nnInteractive.

### Step 1: Preflight Check
Inspect the host environment before creating venvs:
```bash
uv --version || python3 --version   # prefer uv (auto-provisions Python 3.11); python3 >= 3.10 fallback on offline/HPC hosts
free -h                             # check host RAM before launching multi-GB 3D volumes
df -h .                             # check disk space for venvs, checkpoints, and outputs
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || echo "No NVIDIA GPU tooling detected"
```
If `--device cuda` was requested, confirm the physical GPU index `--gpu-index N` exists in `nvidia-smi -L`.

### Step 2: Create Virtual Environments (`uv venv` + `uv pip`)
Skip `.venv-sam` or `.venv-nn` only if the user excluded that model family. No `pip install -e .` is required for this repository (`utils/` is imported directly from the repo root). *(If `uv` is unavailable on an offline/HPC host, fall back to `python3 -m venv` + `pip`.)*

1. **SAM / EffMedSAM2 environment (`.venv-sam`):**
   *(Install the pinned `MedSAM2` checkout editable `-e` so upstream EfficientTAM Hydra config files are preserved; `requirements/sam.txt` includes `setuptools` and `wheel` for `--no-build-isolation`.)*
   - **CPU-only:**
     ```bash
     uv venv --python 3.11 .venv-sam
     uv pip install --python .venv-sam/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
     uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
     git clone https://github.com/Bardli/MedSAM2.git .venv-sam/src/MedSAM2
     git -C .venv-sam/src/MedSAM2 checkout --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
     SAM2_BUILD_CUDA=0 uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2
     ```
   - **CUDA GPU:**
     ```bash
     uv venv --python 3.11 .venv-sam
     uv pip install --python .venv-sam/bin/python torch torchvision
     uv pip install --python .venv-sam/bin/python -r requirements/sam.txt
     git clone https://github.com/Bardli/MedSAM2.git .venv-sam/src/MedSAM2
     git -C .venv-sam/src/MedSAM2 checkout --detach 333419e40353e55f4e4b191cb6cd3a238bd0b180
     uv pip install --python .venv-sam/bin/python --no-build-isolation -e .venv-sam/src/MedSAM2
     ```

2. **nnInteractive environment (`.venv-nn`):**
   ```bash
   uv venv --python 3.11 .venv-nn
   # For CPU-only add: --index-url https://download.pytorch.org/whl/cpu
   uv pip install --python .venv-nn/bin/python torch torchvision
   uv pip install --python .venv-nn/bin/python -r requirements/nninteractive.txt
   ```

### Step 3: Offline Self-Test
Verify resource profiling, CT input loading, prompt geometry, final-only postprocessing, case-scoped Tiny exemptions (`tests/test_exemptions.py`), 1.25× nodal prompt geometry/manifest/subset output (`tests/test_nodal.py`), standalone CLIs, single-CSV Option A reporting, and vertical CSV concatenation before running real checkpoints:
```bash
uv pip install --python .venv-sam/bin/python pytest
.venv-sam/bin/pytest -v
```
All offline tests must pass before proceeding (`tests/test_cuda_cold_start.py` skips automatically when CUDA PyTorch/hardware is unavailable).

### Step 4: Download & Verify Checkpoints
Download and SHA-256-verify all three default checkpoints (`RECIST-EffTiny-m8`, `MedSAM2`, and `nnInteractive_v1.0`) into `./assets` against `configs/weights.sha256`:
```bash
bash scripts/download_weights.sh
```
Confirm `assets/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt` (and the `MedSAM2` / `nnInteractive_v1.0` files) passed verification.

### Step 5: Validate Input NPZs (HU & Normalized/Windowed Channels)
Inspect at least one input `.npz` (without leaking patient IDs or CT arrays) to confirm keys, shape, dtype, and `utils/ct_inputs.py` compatibility:
- Expected arrays: `imgs` `(Z, Y, X)`, `recist` integer `(Z, Y, X)`, `spacing` `(3,)` `[sx, sy, sz]` in mm, and optional `gts` (or `gts_hidden`).
- Both dataset channels are supported in `utils/ct_inputs.py`:
  - **HU channel:** `intensity_encoding="nifti_stored_scaled_v1"` with `hu_slope`/`hu_intercept` (decoded to `float64` HU by `raw_hu()`/`nninteractive_image()`, and continuously windowed to `float32 [0.0, 1.0]` L40/W400 by `abdomen_image()` without `uint8` truncation), or unencoded raw `imgs` passed through by `nninteractive_image(..., require_raw=False)`.
  - **Normalized / pre-windowed channel (`float32` or legacy `uint8`):** `float32` in `[0.0, 1.0]` or `[0.0, 255.0]` (kept at full `float32` precision through bilinear `cv2.resize`), or legacy `uint8` in `[0, 255]`, accepted by `abdomen_image(..., require_raw=False)`; use `--window windowed` on the public SAM runner with these inputs in `data/inputs/`.
- Pass `--require-raw-hu` only when strictly enforcing `nifti_stored_scaled_v1` HU decoding and rejecting pre-windowed inputs.

### Step 6: Run 1-Case Smoke Test & Audit Telemetry
Run one case per selected method with strict `--num-threads 1` and `--plots`:
```bash
.venv-sam/bin/python infer_effmedsam2.py -i "<INPUT_DIR>" -o runs/smoke_eff --device cpu --num-threads 1 --limit 1 --plots
```
Audit both the human-readable table (`runs/smoke_eff/results.csv`) and the full diagnostic JSON receipt (`runs/smoke_eff/metrics/<case_id>.metrics.json`):
- Leave `--audit-hashes` off during a normal smoke/timing run. Enable it explicitly for file provenance: checkpoint/input hashes are computed before case profiling, the prediction hash afterwards. Optional digests may be null; required manifest identity checks still apply.
- In `runs/smoke_eff/results.csv`:
  - Read columns by name. The native schema has 25 columns (including two GPU fields). Verify `model_run_time` (s), `model_run_time_peak_RAM` (MiB), and `model_run_time_AUC_RAM` (MiB·s) against the union of model loading, image preprocessing, inference and any postprocessing. No CT loading, output saving or gaps. The three values repeat per invocation: deduplicate before aggregating, never sum over lesion rows. Missing/insufficient observations are not zero. See [metric definitions](docs/metrics_and_evaluation.md#model-run-measurements-appended-columns).
  - `total_model_time_load_infer_post_s` equals `model_loading_time_s + model_inference_time_s + postprocessing_time_s` (on multi-lesion CTs, shared timings `model_loading_time_s`, `data_loading_time_s`, `image_preprocessing_time_s`, `output_saving_time_s`, and `total_end_to_end_time_including_io_s` are recorded on the 1st prompted lesion row and `0.0` on subsequent rows, while `ram_auc_mb_s` and `gpu_memory_auc_mb_s` are integrated per prompted lesion span with the 1st lesion holding shared case overhead so the per-CT sum matches `AUC_*_Time_MB_s`; unmeasured GPU stays blank `""`).
  - `total_end_to_end_time_including_io_s >= total_model_time_load_infer_post_s` on the 1st lesion row.
  - `peak_ram_mb > 0`, `ram_auc_mb_s >= 0`, `ground_truth_recist_length_mm > 0`, and `predicted_recist_length_mm` / `predicted_volume_ml` / `dice_score` reflect the final saved output.
  - No intermediate `post_*` columns or `predictions_postprocessed/` directories are produced.
- In `runs/smoke_eff/metrics/<case_id>.metrics.json`:
  - `status == "ok"` and `metrics.ram_baseline_mb > 0`.
  - **On `--device cpu`:**
    - If `metrics.gpu_monitor_status == "measured"`: confirm `metrics.gpu_sanity_ok is True` and `metrics.MaxGPU_Mem_MB == 0.0` (and `peak_gpu_memory_mb == 0.0`, `gpu_memory_auc_mb_s == 0.0` in `results.csv`).
    - If running on a CPU-only machine without NVIDIA tooling (`metrics.gpu_monitor_status == "unavailable"`): confirm `metrics.gpu_sanity_ok is None` and `peak_gpu_memory_mb` / `gpu_memory_auc_mb_s` are blank in `results.csv` (not `0.0`).
    - Never accept `gpu_monitor_status` in `{"query_failed", "partial"}` as zero VRAM.
  - **On `--device cuda --gpu-index N`:** confirm `metrics.gpu_monitor_status == "measured"` and nonzero GPU usage on physical card `N`.
- **If running [`infer_nodal.py`](infer_nodal.py) (`tiny` or `medsam2`):**
  - Confirm a fresh output directory was created, `results.csv` contains **only** the `confirmed_short_axis_ids` from the manifest (never zero-fill unselected lesions in the same CT), and downstream joins match on `(case_id, lesion_id)` rather than row order.
  - Confirm `metrics/<case_id>.metrics.json` and the prediction NPZ provenance record `nodal_protocol == "confirmed-nodal-short-to-long-1.25-v1"`, `nodal_manifest_sha256`, `window_sha256`, `confirmed_short_axis_ids`, and `nodal_geometry` (plus `postprocess_actions` with nominal clip radius for `tiny`).

Unless the user explicitly requested an unattended full run in Step 0, share the 1-case `results.csv` summary and wait for confirmation before launching the full dataset.

### Step 7: Full Run, CSV Merge & Final Report
Run each requested script without `--limit`, then concatenate the per-model `results.csv` files directly into `merged_results.csv` with `merge_csvs.py` (same columns, no pivoting):
```bash
.venv-sam/bin/python infer_effmedsam2.py -i "<INPUT_DIR>" -o runs/EffMedSAM2 --device "<cpu|cuda>" --num-threads 1 --plots
.venv-sam/bin/python infer_medsam2.py -i "<INPUT_DIR>" -o runs/MedSAM2 --device "<cpu|cuda>" --num-threads 1 --plots
.venv-nn/bin/python infer_nninteractive.py -i "<INPUT_DIR>" -o runs/nnInteractive_box --prompt-mode box --device "<cpu|cuda>" --num-threads 1 --plots

.venv-sam/bin/python merge_csvs.py -i runs/EffMedSAM2 runs/MedSAM2 runs/nnInteractive_box -o runs/merged/merged_results.csv
```
Summarize observed results from:
- `runs/merged/merged_results.csv`
- Per-model `<output-dir>/results.csv` files and `metrics/*.metrics.json` (explicitly flagging any non-`"ok"` cases if present).

---

## Part B — Strict Execution, HU & Repo Hygiene Policy

### 1. Execution & Model-Loading Invariants
1. **Fresh model reload per case:** Model construction and checkpoint loading execute inside every case loop iteration, are counted in `total_model_time_load_infer_post_s` (`model_loading_time_s + model_inference_time_s + postprocessing_time_s`), and explicitly clean up (`del`, `gc.collect()`, `empty_cache()`) after each case.
2. **Postprocessing inside profiler & final-only output:** `moving_centroid` postprocessing executes inside `CaseProfiler.phase("postprocessing_time")`, and only the final prediction NPZ and final Dice/volume columns are written.
3. **RECIST prompt alignment:** Slice discovery (`find_recist_slices`) and 2D prompt extraction run inside `image_preprocessing_time_s` so `model_inference_time_s` and per-lesion timing cover pure inference symmetrically.
4. **Serial single-threaded default (`--num-threads 1`):** Sets `torch.set_num_threads(1)`, `torch.set_num_interop_threads(1)`, and `OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/BLIS_NUM_THREADS=1` before importing PyTorch to keep host RAM bounded and timings stable.
5. **Strict CPU isolation & physical GPU mapping:**
   - `--device cpu`: forces `CUDA_VISIBLE_DEVICES=""` and `NVIDIA_VISIBLE_DEVICES="void"` before importing PyTorch and asserts `torch.cuda.is_available() == False`, while querying **all** physical GPUs via NVML.
   - `--device cuda --gpu-index N`: sets `CUDA_VISIBLE_DEVICES=N` before importing PyTorch (calling `reset_cuda_peaks(torch_device)` on GPU cases) and passes physical index `N` to `CaseProfiler` so NVML monitors physical card `N`.
6. **Failure telemetry & `gpu_monitor_status` semantics:** Stale `<case>.metrics.json` is cleared before each case; failed cases record `status="failed(exception)"` and observed RAM/GPU metrics. Never conflate unmeasured/failed NVML queries (`None` -> blank cell; `gpu_monitor_status` in `{"unavailable", "query_failed", "partial"}`) with a verified `0.0 MiB` measurement (`gpu_monitor_status == "measured"`).
7. **Opt-in 1.25× nodal subset invariant ([`infer_nodal.py`](infer_nodal.py)):** Operates on one primary CT and a fresh non-existing output directory per run, gated by primary and window SHA-256 hashes and explicit positive `confirmed_short_axis_ids`; never infers anatomy, overwrites outputs, or alters ordinary scripts and `nnInteractive`.

### 2. Input Channels: HU & Normalized/Windowed
- For the model runners, one named SAM window applies to the folder; the filename does not choose it. The older site-selected path is for advanced replay only.
- **HU channel:** `nifti_stored_scaled_v1` reconstructs `float64` HU for `nnInteractive` and windows continuously to `float32 [0.0, 1.0]` (`L40/W400`) for `EffMedSAM2`/`MedSAM2`; direct unencoded `imgs` passes through to `nninteractive_image(..., require_raw=False)`.
- **Normalized / pre-windowed channel (`float32` or legacy `uint8`):** `float32` in `[0.0, 1.0]` or `[0.0, 255.0]` (resized in `float32` via bilinear `cv2.resize`) or legacy `uint8 [0, 255]`.

### 3. Public Repo Hygiene
- Never commit patient CT scans, real case identifiers, private manifests, model weights (`.pt`/`.pth`), `.npz`/`.nii.gz` files, outputs (`runs/`), secrets, or internal filesystem/cluster paths.
- Before pushing changes, run `pytest -v`, `python -m compileall -q`, and a repository grep check for private paths or credentials.
