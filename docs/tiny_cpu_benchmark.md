# Tiny CPU inference with a frozen lesion roster
Use one fresh cold process, one physical input and one route per invocation. The
approved source roster, not the contents of the prediction NPZ, determines the report.
For the base route, run `.venv-sam/bin/python run_effmedsam2.py direct` with `--tiny-low-memory --tiny-sparse-label-io --benchmark-cpu-report --benchmark-roster ONE_ROSTER.json`.
For this frozen, hash-bound replay, supply the previous source filenames and explicit EAY window twin. For ordinary inference on EAY Final use `run_effmedsam2.py --window lung` (or another appropriate preset); the folder window is explicit and does not require a twin. Standard base-path
inputs may have additional labels: they are **not silently removed from inference**;
only the frozen target rows are exported in the CPU23 table. Nodal inference still requires the original
SHA-bound short-axis manifest; base exemptions do not replace it. Retain original
voxel IDs, GT counts and old public case aliases. The orchestrator must verify the
input/window identity once at staging and use the frozen e40 checkpoint; matching a
filename alone is not proof. No new hashing of full CT volumes inside timed phases.

- `results.csv`: original 22 fields plus the 3 four-phase fields. Native scope and case name.
- `results_cpu23.csv`: historical 20 CPU fields plus those same 3 values, only frozen target rows.
  No fake GPU zero, missing values, default Dice or copied historical timing. First-row-only
  legacy fields follow the original native allocation; do not sum target rows for case resources.
- `metrics/*.metrics.json`: samples, six canonical spans, per-lesion timers and additional
  wall-clock substage durations and call counts under `cpu_stage_timers_v1`. Substages can
  nest and must not be summed with parent times. Some are path-specific. GPU sync and
  extra RSS polling were not added. Periodic sampling remains 0.1 s plus phase boundaries.
- `report_timers.json`: invocation key and timing of preflight and reporting outside the
  model phases. The final receipt cannot include its own write time; interpreter startup,
  queue time, transfer and shell teardown are outside this benchmark.
- `model_run_time` (s), `model_run_time_peak_RAM` (MiB), `model_run_time_AUC_RAM` (MiB·s)
  use only model load, image preprocessing, inference and postprocessing. Repeated per
  invocation, not per lesion. Dice and mask ID rules are not changed.
  CT loading, scan hash, writer setup and output saving are excluded from the three.
- For a paired storage comparison, omit only `--tiny-sparse-label-io` in the reference arm.
  With the flag, sparse integer GT/RECIST labels retain their original values and slice indices;
  densely occupied volumes fall back to dense storage. Empty output planes reuse the same zero bytes.
  It does not imply cache reordering, a compact checkpoint, or `malloc_trim`.
- On Linux, add `--paired-load-trace` to **both** arms if you need the load-stage diagnostics.
  These six snapshots use main-process RSS and weak references to the decoded arrays. A dead reference
  is not proof that the allocator returned all pages to the OS. Do not use the snapshots in place
  of the sampled process-tree RSS or RAM-time integral.
- Once all jobs have completed, aggregate each dataset separately, privately:
  `python -m scripts.collect_tiny_cpu23 --plan plan.csv --runs ROOT --dataset EAY131 --output NEW_EAY131.csv`.
  Expected layout: `ROOT/DATASET/INPUT_TASK/ROUTE/{results_cpu23.csv,report_timers.json}`.
  The collector checks identities and emits the historical public row order. Never mix
  baseline and optimized jobs or overwrite a reviewed report. Raw JSON/NPZ must be
  retained for verification; the collector is not a substitute for voxel-level validation.
