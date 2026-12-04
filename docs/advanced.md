# Advanced inference and cohort replay

For normal inference use [the release quickstart](../README.md). The separate `run_*.py` commands always pass one named SAM window (default `soft_tissue`), ignore automatic twins, and need no numerical window parameters. In contrast, the lower-level `infer_*.py` CLIs **without** `--window` retain historical input detection and twin handling for old commands. Frozen nodal/CPU23 replay never accepts a folder window override. The standalone CLIs still support explicit input/output/device, manifests, `--limit`, `--plots`, and legacy research workflows; use a separate output directory. The native CSV has 25 columns. A frozen Tiny CPU23 replay needs its own manifest; the quickstart is **not** a replacement for that protocol. Cold starts, timings, and previously published results are not interchangeable across device profiles.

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
.venv-sam/bin/python infer_effmedsam2.py -i data/inputs/case.npz -o runs/tiny_exempt \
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
