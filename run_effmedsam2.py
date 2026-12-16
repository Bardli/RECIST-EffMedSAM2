"""Run EffMedSAM2 Tiny with the installed CPU or GPU profile."""
from __future__ import annotations

from contextlib import nullcontext
import argparse
import gc
import importlib
import math
import os
from pathlib import Path
import random
import sys

from utils.exemptions import load_policy
from utils.release_profile import Profile, add_io_options, execute, reserve_output
from utils.windows import add_window_argument

PROFILE = Profile("tiny", ".venv-sam", Path(__file__).name, "RECIST-EffTiny-m8/")

SEED = 2024
IMAGE_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BOX_SCALE = 1.0
Z_SLAB_SCALE = 1.6

DEFAULT_CHECKPOINT = Path("assets/RECIST-EffTiny-m8/checkpoints/checkpoint_40.pt")
DEFAULT_CFG = "configs/efficienttam_ti_512x512.yaml"


def resolve_cfg(cfg: str | None) -> str:
    pkg = importlib.import_module("efficient_track_anything")
    pkg_dir = Path(pkg.__file__).resolve().parent
    rel = DEFAULT_CFG
    if cfg is None:
        cand = pkg_dir / rel
    else:
        p = Path(cfg).expanduser()
        cand = p.resolve() if p.is_file() else (pkg_dir / cfg).resolve()
    if not cand.is_file():
        raise FileNotFoundError(
            f"Config YAML not found: {cand} (install MedSAM2 editable via -e .venv-sam/src/MedSAM2)"
        )
    canonical = pkg_dir / DEFAULT_CFG
    if cfg is not None and (not canonical.is_file() or cand.read_bytes() != canonical.read_bytes()):
        raise ValueError("The release supports only the pinned EffMedSAM2 Tiny architecture.")
    return "/" + str(canonical)


def _normalized_tensor(planes):
    """Resize each selected plane independently, then apply the fixed training constants."""
    import numpy as np
    import torch
    from utils.ct_inputs import resize_grayscale_to_rgb_and_resize

    if planes.shape[1:] == (IMAGE_SIZE, IMAGE_SIZE):
        rgb = np.repeat(planes[:, None], 3, axis=1).astype(np.float32, copy=False)
    else:
        rgb = resize_grayscale_to_rgb_and_resize(planes, IMAGE_SIZE)
    tensor = torch.from_numpy(rgb)
    tensor -= torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
    tensor /= torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]
    return tensor


def _add_z_option(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adaptive-z", action="store_true",
                       help="Use 3 mm for effective RECIST >=20 mm only if at least 10 frames remain and fewer frames are needed")
    group.add_argument("--z-spacing-mm", type=float, default=None, metavar="MM",
                        help="Experimental per-lesion Z downsampling for spacing below MM, e.g. 3")


def main(argv=None, *, nodal: bool = False) -> int:
    # Edit these startup defaults here, or override them on the command line.
    input_dir = None     # None: use the profile's data/inputs/ folder
    output_root = None   # None: use runs/ in the repository
    window = "soft_tissue"  # soft_tissue, lung, bone, or windowed

    argv = sys.argv[1:] if argv is None else list(argv)
    if not nodal and argv[:1] != ["direct"]:
        parser = argparse.ArgumentParser(
            description=__doc__, epilog="Explicit inference options: %(prog)s direct --help"
        )
        add_io_options(parser, input_dir=input_dir, output_root=output_root)
        add_window_argument(parser, default=window)
        _add_z_option(parser)
        return execute(PROFILE, parser.parse_args(argv))

    ap = argparse.ArgumentParser(description=__doc__)
    if not nodal:
        argv = argv[1:]
        ap.prog += " direct"
    ap.add_argument("-i", "--input-dir", type=Path, required=nodal, default=Path("data/inputs"), help="Input NPZ file or folder")
    ap.add_argument("-o", "--output-dir", type=Path, required=nodal, default=Path("runs/EffMedSAM2"), help="Output folder")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to checkpoint (.pt)")
    ap.add_argument("--model-size", choices=("tiny",), default="tiny", help=argparse.SUPPRESS)
    ap.add_argument("--cfg", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--model-name", type=str, default=None, help="Model name written into CSVs (default: EffMedSAM2)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpu-index", type=int, default=None, help="Physical GPU index when --device cuda")
    ap.add_argument("--num-threads", type=int, default=1, help="Threads per run (default: 1)")
    add_window_argument(ap, default=None)  # No flag on legacy CLIs preserves historical replay.
    ap.add_argument("--window-dir", type=Path, default=None, help="Optional pre-windowed/normalized twin dir")
    ap.add_argument(
        "--postprocess",
        choices=("moving_centroid", "none"),
        default="moving_centroid",
        help="Postprocessing applied before saving final prediction (default: moving_centroid)",
    )
    policy = ap.add_mutually_exclusive_group()
    policy.add_argument("--exempt-ids", type=int, nargs="+", metavar="ID",
                        help="Tiny: skip moving-centroid clipping for these original lesion IDs (single input file)")
    policy.add_argument("--exempt-manifest", type=Path, metavar="JSON",
                        help="Tiny: per-input SHA256 to exempt ID lists (recist-exempt-v1)")
    ap.add_argument("--shift", type=int, default=0, help="Box padding in pixels")
    ap.add_argument("--gt-key", choices=("auto", "gts", "gts_hidden"), default="auto")
    ap.add_argument("--gts-path", type=Path, default=None)
    ap.add_argument("--require-raw-hu", action="store_true")
    ap.add_argument("--compile-image-encoder", action="store_true", help="Enable torch.compile on encoder (GPU)")
    ap.add_argument("--dataset", type=str, default=None, help="Dataset name recorded in CSVs")
    ap.add_argument("--limit", type=int, default=None, help="Process at most N cases")
    ap.add_argument("--recursive", action="store_true", help="Search --input-dir recursively")
    ap.add_argument("--sample-interval", type=float, default=0.1, help="Resource polling interval (s)")
    ap.add_argument("--gpu-tolerance-mb", type=float, default=4096.0)
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--plots", action="store_true", help="Save CPU/RAM/GPU-vs-time plots")
    ap.add_argument("--audit-hashes", action="store_true",
                    help="Hash source, checkpoint and prediction outside the case profiler (default: off)")
    ap.add_argument("--tiny-low-memory", action="store_true",
                    help="Use sparse planes, packed slabs and a per-case feature cache (CPU Tiny only)")
    ap.add_argument("--keep-model-loaded", action="store_true",
                    help="Reuse only model weights across CPU Tiny scans; requires --tiny-low-memory")
    ap.add_argument("--tiny-sparse-label-io", action="store_true",
                    help="CPU Tiny: compact integer label planes and reuse zero output bytes")
    ap.add_argument("--paired-load-trace", action="store_true", help="Linux-only diagnostic RSS and weak-ref markers, not extra samples for the published metrics")
    ap.add_argument("--benchmark-cpu-report", action="store_true",
                    help="Strict cold Tiny CPU benchmark: diagnostic stage timers + results_cpu23.csv")
    ap.add_argument("--benchmark-roster", type=Path, help="One frozen dataset/input/route target manifest")
    _add_z_option(ap)
    ap.set_defaults(overwrite=False)  # Never mix runs, including direct mode.
    if nodal:
        ap.add_argument("--nodal-manifest", required=True, type=Path, help="Hash-bound confirmed short-axis IDs for this input")
    args = ap.parse_args(argv)
    return _run_inference(args, nodal=nodal)


def _run_inference(args: argparse.Namespace, *, nodal: bool) -> int:
    from utils.monitor import apply_thread_env, configure_device_env

    if args.window and (args.window_dir or args.require_raw_hu or nodal or getattr(args, "benchmark_cpu_report", False)):
        raise SystemExit("--window cannot override an explicit twin, strict raw-HU or frozen protocol.")
    from utils.stage_timer import StageTimers
    if args.tiny_sparse_label_io and (not args.tiny_low_memory or args.model_size != "tiny" or args.device != "cpu"):
        raise SystemExit("--tiny-sparse-label-io requires --tiny-low-memory and CPU Tiny")
    strict = args.benchmark_cpu_report
    adaptive = args.adaptive_z
    if adaptive:
        from utils.z_resampling import ADAPTIVE_TARGET_MM, adaptive_batch
    target_z = ADAPTIVE_TARGET_MM if adaptive else args.z_spacing_mm
    if target_z is not None:
        if not math.isfinite(target_z) or target_z <= 0:
            raise SystemExit("--z-spacing-mm must be finite and positive")
        if strict:
            raise SystemExit("Z resampling changes the frozen benchmark protocol")
    if args.paired_load_trace and not strict:
        raise SystemExit("--paired-load-trace needs strict CPU benchmark mode")
    if strict and (args.device != "cpu" or args.model_size != "tiny" or args.num_threads != 1
                   or not args.tiny_low_memory or args.keep_model_loaded or args.overwrite
                   or args.postprocess != "moving_centroid" or args.sample_interval != 0.1):
        raise SystemExit("--benchmark-cpu-report requires cold single-thread CPU Tiny, low memory, "
                         "moving_centroid, 0.1 s sampling and no overwrite")
    if bool(args.benchmark_roster) != strict:
        raise SystemExit("Pass --benchmark-cpu-report and --benchmark-roster together")
    if strict and (not args.input_dir.is_file() or args.input_dir.suffix.lower() != ".npz"
                   or args.model_name not in (None, "EffMedSAM2") or args.shift != 0 or args.cfg
                   or args.gts_path or args.dataset not in ("CancerVerse","MerlinPlus","EAY131")):
        raise SystemExit("Strict reporting requires an explicit cohort, one physical NPZ and the published Tiny protocol")
    if strict and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("Strict CPU report requires a fresh or empty output directory")
    run_clock = StageTimers(strict)
    if strict:
        from utils.cpu_report import read_scope
        scope = run_clock.call("read_benchmark_roster", read_scope, args.benchmark_roster, args, nodal)
    if args.num_threads < 1:
        raise SystemExit("--num-threads must be >= 1")

    if args.tiny_low_memory and (args.device != "cpu" or args.model_size != "tiny"):
        raise SystemExit("--tiny-low-memory supports CPU Tiny only")
    if args.keep_model_loaded and not args.tiny_low_memory:
        raise SystemExit("--keep-model-loaded requires --tiny-low-memory")
    try:
        policy = run_clock.call("load_exemption_policy", load_policy, args)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Invalid exemption policy: {exc}") from exc
    configure_device_env(args.device, args.gpu_index)
    apply_thread_env(args.num_threads)

    import numpy as np
    from utils.nodal import bind_request, derived_geometry
    from utils.z_resampling import ZSlab, ZBatch, write_propagation
    nodal_ids, nodal_meta = run_clock.call("bind_nodal_manifest", bind_request, args) if nodal else (None, {})
    if strict and nodal and (nodal_ids != {int(k) for k in scope["gt_voxels"]}
                             or nodal_meta["source_sha256"] != scope["input_sha256"]
                             or nodal_meta["window_sha256"] != scope["window_sha256"]):
        raise ValueError("Nodal protocol differs from frozen benchmark roster")
    import torch
    from efficient_track_anything.build_efficienttam import build_efficienttam_video_predictor_npz

    from utils.csv_io import write_model_csv
    from utils.ct_inputs import (
        abdomen_image,
        auto_window_dir,
        discover_cases,
        load_gt,
        stored_hu_input,
        window_hu_planes,
        resolve_window_npz,
    )
    from utils.eay_window import EayHU, primary_sam_ct
    from utils.folder_ct import FolderHU, folder_sam_ct
    from utils.device_memory import reset_cuda_peaks
    from utils.monitor import CaseProfiler, plot_case, write_json_atomic
    from utils.postprocess import finalize_and_save_predictions
    from utils.prompts import find_recist_slices, recist_bbox, recist_diameter, recist_length_mm
    from utils.storage import IndependentPredictionWriter, sha256

    if args.device == "cpu" and torch.cuda.is_available():
        raise RuntimeError("CPU mode requested, but torch.cuda.is_available() is True.")

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ckpt_path = (args.checkpoint or DEFAULT_CHECKPOINT).resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Run scripts/download_weights.sh or pass --checkpoint."
        )
    cfg_arg = resolve_cfg(args.cfg)
    model_name = args.model_name or (
        "EffMedSAM2_adaptive_z" if adaptive else
        "EffMedSAM2" if target_z is None else f"EffMedSAM2_z{target_z:g}mm"
    )
    window_dir = None if args.window else auto_window_dir(args.input_dir, args.window_dir)
    cases = discover_cases(args.input_dir, limit=args.limit, recursive=args.recursive)

    out_dir = args.output_dir.resolve()
    pred_dir = out_dir / "predictions"
    metrics_dir = out_dir / "metrics"
    plots_dir = out_dir / "plots"
    reserve_output(out_dir, cases)

    torch_device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    dataset_label = args.dataset or (args.input_dir.parent.name if args.input_dir.is_file() else args.input_dir.name)
    ckpt_sha = run_clock.call("checkpoint_hash", sha256, ckpt_path) if args.audit_hashes else None

    records: list[dict] = []
    failures = 0
    persistent_model = None
    if args.tiny_low_memory:
        from utils.tiny_cpu import SparsePredictionWriter, frame_cache
    writer_type = SparsePredictionWriter if args.tiny_low_memory else IndependentPredictionWriter

    for idx, case_path in enumerate(cases):
        clock = StageTimers(strict)
        case_id = case_path.stem
        out_npz = pred_dir / case_path.name
        metrics_json = metrics_dir / f"{case_id}.metrics.json"
        if out_npz.exists() or metrics_json.exists():
            raise FileExistsError(f"Conflicting output for {case_id}: {out_dir}")
        # SHA-keyed selection is a preflight, not a measured model or I/O phase.
        if nodal:
            source_sha = nodal_meta["source_sha256"]  # bind_request already verified it.
        elif args.audit_hashes or (policy is not None and policy.by_input is not None):
            source_sha = clock.call("input_hash", sha256, case_path)
        else:
            source_sha = None

        reset_cuda_peaks(torch_device)
        predictor = None
        record: dict | None = None

        with CaseProfiler(
            device=args.device,
            gpu_index=args.gpu_index,
            sample_interval=args.sample_interval,
            gpu_tolerance_mb=args.gpu_tolerance_mb,
        ) as profiler:
            try:
                # 1. Model loading (counted in total_model_time_load_infer_post_s)
                with profiler.phase("model_loading_time"):
                    overrides = (
                        []
                        if (args.compile_image_encoder and args.device == "cuda")
                        else ["++model.compile_image_encoder=false"]
                    )
                    if persistent_model is None:
                        predictor = build_efficienttam_video_predictor_npz(
                            cfg_arg,
                            str(ckpt_path),
                            device=str(torch_device),
                            hydra_overrides_extra=overrides,
                        )
                        if args.keep_model_loaded:
                            persistent_model = predictor
                    else:
                        predictor = persistent_model

                # 2. Data load & decompression (excluded from total_model_time_load_infer_post_s)
                with profiler.phase("data_loading_time"):
                    trace = None
                    if args.paired_load_trace:
                        from utils.load_trace import LoadTrace
                        trace = LoadTrace(profiler._start_mono)
                    if trace: trace.mark("before_recist")
                    raw = None
                    eay = None
                    window_metadata = ({"window_name": "windowed", "window_policy": "already_windowed"}
                                       if args.window == "windowed" else {})
                    win_npz = clock.call("resolve_window_source", resolve_window_npz, case_path, args.input_dir, window_dir, required=args.window_dir is not None)
                    with np.load(case_path, allow_pickle=False) as npz_data:
                        with clock.stage("read_spacing_recist_gt"):
                            spacing = np.asarray(npz_data["spacing"])
                            if target_z is not None and (
                                spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
                            ):
                                raise ValueError("Expected positive finite XYZ spacing")
                            recist = np.asarray(npz_data["recist"])
                            if trace: trace.mark("recist_decoded",recist=recist)
                            if args.tiny_sparse_label_io:
                                from utils.sparse_labels import compact_labels
                                recist = clock.call("compact_recist", compact_labels, recist)
                            if trace: trace.mark("after_recist_policy")
                            gts_3d, _ = load_gt(npz_data, args.gt_key, case_path.name, args.gts_path)
                            if trace: trace.mark("gt_decoded",gt=gts_3d)
                            if args.tiny_sparse_label_io:
                                gts_3d = clock.call("compact_gt", compact_labels, gts_3d)
                            if trace: trace.mark("after_gt_policy_before_image")
                        if win_npz is not None:
                            with clock.stage("load_window_twin"):
                                with np.load(win_npz, allow_pickle=False) as w_data:
                                    img_3d = abdomen_image(w_data, require_raw=False)
                        elif not args.window and args.tiny_low_memory and "intensity_encoding" in npz_data:
                            raw = clock.call("decode_stored_hu", stored_hu_input, npz_data)
                            img_3d = None  # Do not allocate a full windowed CT.
                        else:
                            image = (clock.call("load_image_and_window", folder_sam_ct, npz_data, args.window)
                                     if args.window else
                                     clock.call("load_image_and_window", primary_sam_ct, npz_data, case_path, args.require_raw_hu))
                            if isinstance(image, (EayHU, FolderHU)):
                                window_metadata = image.metadata()
                                if args.tiny_low_memory:
                                    eay, img_3d = image, None
                                else:
                                    img_3d = clock.call("window_eay_volume", image.window)
                            else:
                                img_3d = image
                            del image
                    source = eay.imgs if eay is not None else (raw[0] if raw is not None else img_3d)
                    if trace: trace.mark("image_ready", image=source)
                    original_shape = source.shape
                    del source
                    if original_shape != recist.shape:
                        raise ValueError(f"Image shape {original_shape} != RECIST shape {recist.shape}")

                # 3. Resize + RGB + ImageNet norm + RECIST prompt extraction (excluded from total_model_time_load_infer_post_s)
                with profiler.phase("image_preprocessing_time"):
                    with clock.stage("prepare_recist_boxes_and_slabs"):
                        video_height, video_width = original_shape[1:]
                        slices_by_label = find_recist_slices(recist)
                        all_slices = slices_by_label
                        axes = {}
                        adaptive_prompts = {}
                        if nodal_ids is not None:
                            if not nodal_ids <= set(slices_by_label):
                                raise ValueError("Unknown or unprompted confirmed lesion IDs")
                            slices_by_label = {i: slices_by_label[i] for i in sorted(nodal_ids)}
                        prepared_prompts: list[tuple[int, int, int, int, int, np.ndarray]] = []
                        for ulab, z_indices in slices_by_label.items():
                            if len(z_indices) != 1:
                                raise ValueError(f"Expected 1 RECIST slice for ID {ulab}, got {z_indices}")
                            z_mid_orig = z_indices[0]
                            recist_2d = (recist[z_mid_orig] == ulab).astype(np.uint8)
                            if nodal:
                                axes[ulab] = derived_geometry(recist_2d, spacing, z_mid_orig)
                                diameter = axes[ulab]["diameter_px"]
                            else:
                                diameter = recist_diameter(recist_2d)
                            z_span = diameter * (((spacing[0] + spacing[1]) / 2.0) / spacing[2])
                            half_z = int(z_span * Z_SLAB_SCALE / 2.0)
                            z_lo = max(0, z_mid_orig - half_z)
                            z_hi = min(original_shape[0] - 1, z_mid_orig + half_z)
                            z_mid = z_mid_orig - z_lo
                            if nodal:
                                axes[ulab]["z_bounds_inclusive"] = [z_lo, z_hi]
                                box_2d = np.array(axes[ulab]["box_xyxy"])
                            else:
                                box_2d = recist_bbox(recist_2d, scale=BOX_SCALE, shift=args.shift)
                            if adaptive:
                                # Use input geometry only, never a measurement from a prediction or GT mask.
                                length_mm = (axes[ulab]["nominal_mm"] if nodal else
                                             recist_length_mm(recist_2d, spacing))
                                adaptive_prompts[ulab] = (z_lo, z_mid_orig, z_hi, length_mm)
                            prepared_prompts.append((ulab, z_mid_orig, z_lo, z_hi, z_mid, box_2d))

                        batch = None
                        if target_z is not None:
                            dz = float(spacing[2])
                            info = {"native_mm": dz, "target_mm": target_z, "applied": False}
                            if adaptive:
                                batch, info = adaptive_batch(adaptive_prompts, dz)
                            elif dz < target_z and prepared_prompts:
                                batch = ZBatch({
                                    lab: ZSlab(lo, seed, hi, dz, target_z)
                                    for lab, seed, lo, hi, _, _ in prepared_prompts
                                })
                                info.update(applied=True, **batch.metadata())
                            window_metadata["z_resampling_v1"] = info
                        if args.tiny_low_memory:
                            needed = (batch.needed if batch is not None else
                                      sorted({z for _, _, lo, hi, _, _ in prepared_prompts for z in range(lo, hi + 1)}))
                            lookup = {z: i for i, z in enumerate(needed)}
                    if raw is None and eay is None:
                        with clock.stage("resize_and_normalize"):
                            if batch is not None:
                                img_tensor = _normalized_tensor(batch.sample(img_3d, None))
                            else:
                                img_tensor = _normalized_tensor(img_3d[needed] if args.tiny_low_memory else img_3d)
                if raw is not None or eay is not None:
                    # Preserve phase definitions: only the HU/window step is charged to Load CT.
                    with profiler.phase("data_loading_time"):
                        packed = (clock.call("window_selected_planes", eay.window, needed) if eay is not None else
                                  clock.call("window_selected_planes", window_hu_planes, raw, needed))
                        del raw, eay
                    with profiler.phase("image_preprocessing_time"):
                        if batch is not None:
                            packed = batch.sample(packed, lookup)
                        img_tensor = clock.call("resize_and_normalize", _normalized_tensor, packed)
                        del packed
                    window_metadata.update(raw_hu_window_z_count=len(needed), raw_hu_source_z_count=original_shape[0])
                if args.tiny_low_memory:
                    del img_3d

                with clock.stage("policy_and_metadata"):
                    exempt_ids = policy.ids_for(source_sha, set(slices_by_label)) if policy is not None else None
                    if strict and (set(exempt_ids or ()) != set(scope["exempt_ids"])
                                   or not set(map(int, scope["gt_voxels"])).issubset(slices_by_label)):
                        raise ValueError("Prompt or exemption mismatch for benchmark roster")
                    policy_info = {} if policy is None else {
                        "exemption_source": "manifest" if policy.by_input is not None else "cli",
                        "exemption_manifest_sha256": policy.manifest_sha256,
                    }
                    metadata = {
                        **window_metadata,
                        **({"tiny_sparse_label_io": True} if args.tiny_sparse_label_io else {}),
                        "dataset": dataset_label,
                        "case_id": case_id,
                        "model_name": model_name,
                        **({"tiny_cpu_path": "low_memory", "keep_model_loaded": args.keep_model_loaded}
                           if args.tiny_low_memory else {}),
                        "device": args.device,
                        "postprocess": args.postprocess,
                        **({**nodal_meta, "nodal_geometry": axes} if nodal else {}),
                        "source_npz": str(case_path),
                        "source_sha256": source_sha,
                        **policy_info,
                        "checkpoint_path": str(ckpt_path),
                        "checkpoint_sha256": ckpt_sha,
                    }
                with clock.writer(writer_type,
                    shape=original_shape,
                    recist=recist,
                    spacing=spacing,
                    gt=gts_3d,
                    metadata=metadata,
                    only_ids=nodal_ids,
                    scratch=args.scratch,
                    **({"verify_archive": args.audit_hashes, "seed_slices": all_slices} if args.tiny_low_memory else {}),
                ) as writer:
                    if args.tiny_sparse_label_io:
                        writer.reuse_zero_bytes = True
                    if strict:
                        writer.stage_timer = clock
                    # 4. Pure model inference (counted in total_model_time_load_infer_post_s)
                    with profiler.phase("model_inference_time"):
                        cache = frame_cache(predictor) if args.tiny_low_memory else nullcontext()
                        with torch.inference_mode(), cache as frame_offset:
                            for ulab, z_mid_orig, z_lo, z_hi, z_mid, box_2d in prepared_prompts:
                                with profiler.lesion_inference(ulab):
                                    with clock.stage("seed_and_initialize"):
                                        if batch is not None:
                                            z_mid = batch.slabs[ulab].mid
                                            img_crop = batch.crop(img_tensor, ulab, frame_offset)
                                        elif frame_offset is None:
                                            img_crop = img_tensor[z_lo : z_hi + 1]
                                        else:
                                            frame_offset(z_lo)
                                            img_crop = img_tensor[lookup[z_lo] : lookup[z_hi] + 1]
                                        writer.mark_attempted(ulab)
                                        state = predictor.init_state(img_crop, video_height, video_width)
                                        _, _, logits = predictor.add_new_points_or_box(
                                            inference_state=state, frame_idx=z_mid, obj_id=1, box=box_2d
                                        )
                                        mask_prompt = (logits[0] > 0.0).squeeze(0).cpu().numpy().astype(np.uint8)
                                        _, _, masks = predictor.add_new_mask(state, frame_idx=z_mid, obj_id=1, mask=mask_prompt)
                                        writer.write_slice(ulab, z_mid_orig, (masks[0] > 0.0).cpu().numpy()[0])
                                    with clock.stage("forward_propagation_and_write"):
                                        write_propagation(
                                            writer, ulab, predictor.propagate_in_video(
                                                state, start_frame_idx=z_mid, reverse=False),
                                            z_lo, batch, reverse=False,
                                        )
                                    with clock.stage("reverse_initialize"):
                                        predictor.reset_state(state)
                                        state = predictor.init_state(img_crop, video_height, video_width)
                                        predictor.add_new_mask(state, frame_idx=z_mid, obj_id=1, mask=mask_prompt)
                                    with clock.stage("reverse_propagation_and_write"):
                                        write_propagation(
                                            writer, ulab, predictor.propagate_in_video(
                                                state, start_frame_idx=z_mid, reverse=True),
                                            z_lo, batch, reverse=True,
                                        )
                                        predictor.reset_state(state)
                    if args.tiny_low_memory:
                        with clock.stage("release_image_tensors"):
                            if prepared_prompts:
                                del img_crop, state, logits, mask_prompt, masks
                            del img_tensor
                    # 5. Final postprocess (counted in total_model_time_load_infer_post_s) + save final NPZ only
                    receipt = finalize_and_save_predictions(
                        writer,
                        out_npz,
                        profiler=profiler,
                        postprocess=args.postprocess,
                        exempt_ids=exempt_ids,
                        nodal_lengths={lab: a["nominal_mm"] for lab, a in axes.items()} if nodal else None,
                        overwrite=args.overwrite,
                        scratch=args.scratch,
                    )

                with clock.stage("case_cleanup"):
                    del predictor
                    predictor = None
                    gc.collect()
                    if torch_device.type == "cuda":
                        torch.cuda.empty_cache()
                record = profiler.finalize(
                    use_ru_maxrss=(idx == 0),
                    extra_metadata={
                        **window_metadata,
                        **({"tiny_sparse_label_io": True} if args.tiny_sparse_label_io else {}),
                        "dataset": dataset_label,
                        "case_id": case_id,
                        "model_name": model_name,
                        "device": args.device,
                        "postprocess": args.postprocess,
                        "num_threads": int(torch.get_num_threads()),
                        "n_lesions": len(receipt["instance_ids"]),
                        "shape_zyx": list(original_shape),
                        "spacing_xyz": [float(s) for s in spacing],
                        "rows": receipt["rows"],
                        **({**nodal_meta, "nodal_geometry": axes} if nodal else {}),
                        **({"postprocess_actions": receipt["postprocess_actions"]} if nodal else {}),
                        **({
                            **policy_info,
                            "postprocess_exempt_ids": receipt["postprocess_exempt_ids"],
                            "postprocess_actions": receipt["postprocess_actions"],
                        } if policy is not None else {}),
                        "status": "ok",
                        "error": "",
                    },
                )
            except BaseException as exc:
                persistent_model = None  # never reuse a predictor after a failed case
                failures += 1
                if predictor is not None:
                    del predictor
                gc.collect()
                record = profiler.finalize(
                    use_ru_maxrss=(idx == 0),
                    extra_metadata={
                        "dataset": dataset_label,
                        "case_id": case_id,
                        "model_name": model_name,
                        "device": args.device,
                        "postprocess": args.postprocess,
                        "num_threads": int(torch.get_num_threads()),
                        "rows": [],
                        "status": "failed(exception)",
                        "error": repr(exc),
                    },
                )

        assert record is not None
        if record.get("error"):
            print(f"{case_id}: {record['error']} (details: {metrics_json})", file=sys.stderr)
        if record["status"] == "ok":
            record.update(source_sha256=source_sha, checkpoint_sha256=ckpt_sha,
                          output_sha256=clock.call("prediction_hash", sha256, out_npz) if args.audit_hashes else None)
        if strict:
            record["cpu_stage_timers_v1"] = clock.report()
            if args.paired_load_trace and record["status"] == "ok":
                record["load_trace_v1"] = trace.events
        run_clock.call("write_metrics_json", write_json_atomic, metrics_json, record)
        if args.plots:
            run_clock.call("plot_case", plot_case, record, plots_dir)
        records.append(record)
        m = record["metrics"]
        print(
            f"[{idx + 1}/{len(cases)}] {model_name} | {case_id} | {record['status']} | "
            f"model_time={m['total_model_time_load_infer_post_s']:.3f}s | end_to_end={m['total_end_to_end_time_including_io_s']:.3f}s | "
            f"MaxRAM={m['MaxRAM_MB']:.1f}MB"
        )

    csv_path = run_clock.call("write_native_csv", write_model_csv, records, out_dir)
    if strict:
        from utils.cpu_report import export_cpu_report
        if not all(records[0]["phase_spans"].get(k) for k in (
                "model_loading_time", "data_loading_time", "image_preprocessing_time",
                "model_inference_time", "postprocessing_time", "output_saving_time")):
            raise RuntimeError("Incomplete six-stage timing record")
        with run_clock.stage("write_cpu23_csv"):
            export_cpu_report(csv_path, records, scope)
        write_json_atomic(out_dir / "report_timers.json", dict(run_clock.report(), invocation={
            "schema": "tiny-cpu23-timing-v1", "dataset": scope["dataset"],
            "input_task": scope["input_task"], "route": scope["route"],
            "source_sample_id": scope["source_sample_id"], "executed_rows": len(records[0]["rows"]),
            "retained_rows": len(scope["gt_voxels"]), "sparse_label_io": args.tiny_sparse_label_io,
        }))
    print(f"Saved: {csv_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
