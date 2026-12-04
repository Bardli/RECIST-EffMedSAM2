# EfficientMedSAM2 Tiny: lower-memory CPU inference

Use the SAM environment and paper Tiny epoch-40 weights from the main README.
CPU Tiny only. Existing commands without these flags, CUDA, MedSAM2 and nnInteractive keep their original execution paths.

~~~bash
# Same per-scan cold starts as the reference. Use other input options exactly as before.
python run_effmedsam2.py direct -i /path/to/inputs -o runs/tiny-compact --device cpu --tiny-low-memory
# Batch throughput: load the model on the first scan; reuse weights on later scans in THIS process.
python run_effmedsam2.py direct -i /path/to/inputs -o runs/tiny-warm --device cpu --tiny-low-memory --keep-model-loaded
# Confirmed nodal short-axis input: same manifest and 1.25 geometry, with a separate new output directory.
python infer_nodal.py tiny -i /path/to/case.npz -o runs/nodal-compact --nodal-manifest /path/to/case.json --tiny-low-memory
~~~

If the reference run requires a windowed twin, supply the identical `--window-dir`. For an optional model-only checkpoint, run
`python scripts/export_tiny_weights.py assets/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt tiny-model-only.pt`
once, then pass `--checkpoint tiny-model-only.pt`. The converter verifies the official source digest and each output tensor. The training file is not changed. For sparse GT/RECIST input and paired load diagnostics, see [Tiny CPU benchmark](tiny_cpu_benchmark.md). Using the original checkpoint directly is supported.

For encoded raw-HU NPZ without a window twin, only the **union of the original RECIST Z slabs** is windowed, resized and normalized. Gaps are not filled and overlapping planes are windowed once. The stored NPZ member still decompresses in full. Each selected plane uses the original float64 HU scale and L40/W400 calculation, then casts once to float32. Skipped planes cannot hide invalid HU: finite integer ranges are checked from their dtype bounds; other inputs are checked plane by plane. The subsequent ImageNet normalization uses the same fixed channel constants. GT, prompts and saved predictions stay on the original full grid; supplied window twins keep their old route. The native metrics JSON records `raw_hu_window_z_count` and `raw_hu_source_z_count` for this path; the CSV schema does not change. Windowing remains charged to CT loading, not to the four model phases.

Each scan has a bounded 12-frame encoder cache keyed by original Z; masks and propagation state are never shared between lesions or scans. Each lesion stores only occupied prediction planes until the final dense-compatible NPZ is streamed. Clipping runs in place and scoring uses same-ID statistics. Normal compact output skips the redundant full ZIP reread; `--audit-hashes` restores the read/CRC check and standard provenance hashes. Both paths write and close the archive before publishing it.

Outputs keep the independent-instance NPZ and 25-column CSV schema. Compare cold to cold for a per-scan benchmark. With reuse enabled, the first scan includes the actual model load; subsequent scans do not. Do not mix these timings with published cold-start measurements. Reduced runtime and peak RSS are workload dependent; no guarantee is made for every scan or GPU.
