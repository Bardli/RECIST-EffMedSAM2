# Optional Z downsampling for EffMedSAM2 Tiny

Use the same input NPZ, checkpoint and CT window in all arms. Use a fresh output root for each run.

```bash
python3 run_effmedsam2.py --window soft_tissue --output-root runs/native-control
python3 run_effmedsam2.py --window soft_tissue --adaptive-z --output-root runs/adaptive
python3 run_effmedsam2.py --window soft_tissue --z-spacing-mm 3 --output-root runs/z3
```

The 25-column results schema stays unchanged. The default model names for these three commands are `EffMedSAM2`, `EffMedSAM2_adaptive_z` and `EffMedSAM2_z3mm`. For EAY131 replay, preserve each original window twin, nodal manifest and exemption policy.

## Adaptive policy

Pass `--adaptive-z` to the profile command, `run_effmedsam2.py direct` or `infer_nodal.py tiny`. The default stays native. The separate `--z-spacing-mm 3` option remains available to reproduce the spacing-only arm. Both flags are experimental, mutually exclusive and excluded from frozen CPU reports.

For each prompt, calculate the inclusive native slab with the usual clipping. Use the rasterized prompt's physical length, or the existing nominal 1.25 times short axis for a confirmed nodal prompt. Choose a 3 mm grid only when native spacing is strictly below 3 mm, effective length is at least 20 mm, the clipped candidate has at least 10 frames including the seed, and the frame count is strictly lower. Use no GT information. The 20 mm and 10-frame thresholds are exploratory.

All selected and original planes share one sampling table and model instance. The cache key represents the sampled plane. Unselected labels use the original seed and native mask thresholding. Selected labels interpolate logits back onto the native grid before thresholding. If no label is selected, use the original image path directly. Metrics and prediction provenance include `z_resampling_v1` with per-label length, input, candidate and actual frame counts, actual spacing, decision and reason. A mixed case has both selected and unselected prompts.

For example, two non-nodal prompts of 14 mm and 40 mm in a 1 mm CT can use different grids. The short prompt stays on its original slices. The longer one uses 3 mm if the cropped volume still meets both frame limits. Match each label in `z_resampling_v1.slabs` to the corresponding `instance_ids` value. Its `model_spacing_mm` field describes inference, while the saved NPZ spacing always describes the original grid.

## Geometry

1. Read XYZ spacing and ZYX image data. Compute the original inclusive slab, box and optional 1.25× nodal geometry first. Apply the selected policy to each crop. Only eligible crops switch to a coarser grid. XY coordinates stay unchanged.
2. Keep the original prompt slice as the exact anchor. On each side, take the ceiling of the distance from anchor to slab endpoint in millimetres divided by the target spacing. Add one for the central frame. A virtual sample beyond a slab endpoint repeats its boundary intensity. This preserves coverage for asymmetric crops without adding output slices.
3. Linearly sample windowed CT intensities along Z before normalization. Pack identical positions once per invocation. The Tiny feature cache uses packed plane IDs. Different seed offsets may need different planes, so monitor memory for overlapping slabs with fractional positions.
4. Propagate in both directions with the existing predictor. Restore adjacent floating-point output logits by linear interpolation to the original slice centers in each direction, then threshold at zero. The existing seed-mask union remains in place. No extra dense logit volume is retained. Original-grid moving-centroid clipping, scoring, output shape, spacing and lesion IDs remain intact. Ground truth and RECIST masks are never resampled.
5. See `z_resampling_v1` in metrics JSON and NPZ provenance. It reports whether resampling ran, native and target spacing, and when active, per-lesion bounds, input and model frame counts, seed indices and the packed frame count. Frame counts measure Z depth. Shared planes can reduce encoder calls.

## Verification

```bash
.venv-sam/bin/python -m pytest -q tests/test_z_resampling.py
TINY_TEST_CHECKPOINT="$PWD/assets/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt" \
  .venv-sam/bin/python -m pytest -q tests/test_z_resampling.py::test_native_z3_dense_vs_compact
```

The real-checkpoint test checks dense and compact paths under the same resampling policy. Test accuracy on your own cohort before adopting the experimental policy. In particular, this first version uses axial linear sampling without a separate anti-alias filter. Interpolation cannot restore unseen anatomy between sampled planes.

For a paired study, keep hardware, thread count, checkpoint and cold-start policy fixed. Compare native-grid Dice, NSD at 2 mm, absolute RECIST diameter error and empty predictions by lesion, including the subset with seven or fewer model frames. Assess timing, peak RSS and RAM integral once per matched invocation. Resampling is charged to image preprocessing and native-grid logit reconstruction to lesion inference. Both count toward model_run_time. Do not infer a seconds-per-case reduction from frame counts alone.
