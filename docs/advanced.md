# Advanced inference and cohort replay

Use the [quickstart](../README.md) for normal inference: the script selects the model environment and CPU/GPU profile. Each model has one Python file. To run with explicit inference settings, use its model environment and put `direct` first (for example, `.venv-sam/bin/python run_effmedsam2.py direct --help`). This bypasses the automatic profile and accepts explicit input, output, device, and model options.

In normal mode the SAM models use one named window per folder (default: `soft_tissue`). In direct mode, omitting `--window` preserves historical input detection and window-twin handling. Frozen nodal/CPU23 replay does not accept a folder window override. Use a separate, fresh output directory for every batch. Direct mode rejects nonempty directories and duplicate case basenames before prediction. The old `--overwrite` option is no longer accepted. To combine batches, merge their CSVs instead of reusing a destination. The native CSV has 25 columns; frozen CPU23 reporting also requires a manifest. Do not mix timings from different device profiles.

- [Confirmed short-axis routing (Tiny and MedSAM2)](nodal_prompts.md)
- [Tiny CPU optimization](tiny_cpu_performance.md) and [frozen CPU23 reporting](tiny_cpu_benchmark.md)
- [Metric definitions, CSV merge and tests](metrics_and_evaluation.md)

`--audit-hashes` is opt-in for normal inference. Downloads and manifest-bound protocols still verify their required hashes. To concatenate CSVs from one device, for example:

```bash
.venv-sam/bin/python merge_csvs.py --runs-dir runs/cpu -o runs/merged/cpu.csv
```

## Exempt specific Tiny lesions from moving-centroid clipping

Exemption skips **only** the postprocessing disk clip: inference, storage, and same-ID
scoring still run. Pass original positive lesion IDs, not zero-based channel indices.
Without either flag the existing behavior is unchanged. No organ class is inferred.

For a single input file (IDs `2` and `19` are examples):
```bash
.venv-sam/bin/python run_effmedsam2.py direct -i data/inputs/case.npz -o runs/tiny_exempt \
  --model-size tiny --postprocess moving_centroid --exempt-ids 2 19
```

For multiple cases use `--exempt-manifest exemptions.json` **instead of** `--exempt-ids`.
The JSON maps the SHA256 of each **actual primary input NPZ** to the IDs exempt in that
file. Use an explicit empty list for a case with no exemptions. Do not hash a window
twin, a NIfTI, or the parent of a repacked input. Compute digests for example with
`sha256sum data/inputs/*.npz`. Manifest shape (replace the sample key with a real digest):

```json
{"schema":"recist-exempt-v1","inputs":{"0000000000000000000000000000000000000000000000000000000000000000":[2,19]}}
```

Unknown input hashes or unknown/unprompted IDs cause the case to fail rather than silently
clipping or scoring it. The two options require Tiny + moving centroid. Direct IDs cannot
be applied directory-wide. Use separate output roots for same-named physical inputs.
A manifest does **not** select lesions for inference or change CT window, box, or prompt.
Keep private cohort manifests outside this public repository.

When a policy is supplied, the prediction NPZ provenance and per-case metrics JSON
record `postprocess_exempt_ids`, per-ID `postprocess_actions` (including
`exempt_by_id` and removed voxels), the policy source and, for manifests, its SHA256.
The native `results.csv` keeps the same columns and includes exempt lesions.
