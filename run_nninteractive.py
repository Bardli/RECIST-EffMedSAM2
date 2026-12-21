"""Run nnInteractive (box, points and scribble) with the installed CPU or GPU profile."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
from pathlib import Path
import sys
from typing import Any

from utils.release_profile import Profile, add_io_options, execute, reserve_output

PROFILE = Profile("nninteractive", ".venv-nn", Path(__file__).name, "nninteractive_hf_models/")

DEFAULT_CHECKPOINT = Path("assets/nninteractive_hf_models/models/nnInteractive_v2.0")
OFFICIAL_DATASET_NAME = "Dataset243_nnInteractiveV5"
DEFAULT_MODEL_NAMES = {
    "box": "nnInteractive_box",
    "3pt_25": "nnInteractive_point",
    "line": "nnInteractive_scribble",
}


def detect_fold(checkpoint_dir: Path) -> int | str:
    folds = sorted(d for d in os.listdir(checkpoint_dir) if d.startswith("fold_"))
    if not folds:
        raise FileNotFoundError(f"No fold_* directory under {checkpoint_dir}")
    return "all" if "fold_all" in folds else int(folds[0].split("_")[1])


def main(argv=None) -> int:
    # Edit these startup defaults here, or override them on the command line.
    input_dir = None     # None: use the profile's data/inputs/ folder
    output_root = None   # None: use runs/ in the repository
    prompt_mode = None   # None: all three; or "box", "3pt_25", "line"

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] != ["direct"]:
        parser = argparse.ArgumentParser(
            description=__doc__, epilog="Explicit inference options: %(prog)s direct --help"
        )
        add_io_options(parser, input_dir=input_dir, output_root=output_root)
        parser.add_argument("--prompt-mode", choices=("box", "3pt_25", "line"), default=prompt_mode,
                            help=f"Select one RECIST prompt (default: {prompt_mode or 'all three modes'}).")
        return execute(PROFILE, parser.parse_args(argv))

    ap = argparse.ArgumentParser(description=__doc__)
    argv = argv[1:]
    ap.prog += " direct"
    ap.add_argument("-i", "--input-dir", type=Path, default=Path("data/inputs"), help="Input NPZ file or folder")
    ap.add_argument("-o", "--output-dir", type=Path, default=None, help="Output folder (default: runs/<model_name>)")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="nnInteractive_v2.0 directory")
    ap.add_argument("--expect-model", type=str, default=OFFICIAL_DATASET_NAME, help="Expected dataset_name in plans.json")
    ap.add_argument("--prompt-mode", choices=("box", "3pt_25", "line"), default="box")
    ap.add_argument("--model-name", type=str, default=None, help="Model name written into CSVs")
    ap.add_argument("--interaction", choices=("batch", "progressive"), default="batch")
    ap.add_argument("--scribble-stroke", choices=("board", "raw", "skeleton", "skeleton_thick"), default="skeleton")
    ap.add_argument("--scribble-inset", type=float, default=3.0)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpu-index", type=int, default=None, help="Physical GPU index when --device cuda")
    ap.add_argument("--num-threads", type=int, default=1, help="Threads per run (default: 1)")
    ap.add_argument("--require-raw-hu", action="store_true")
    ap.add_argument("--native-ct-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--dataset", type=str, default=None, help="Dataset name recorded in CSVs")
    ap.add_argument("--limit", type=int, default=None, help="Process at most N cases")
    ap.add_argument("--recursive", action="store_true", help="Search --input-dir recursively")
    ap.add_argument("--sample-interval", type=float, default=0.1, help="Resource polling interval (s)")
    ap.add_argument("--gpu-tolerance-mb", type=float, default=4096.0)
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--plots", action="store_true", help="Save CPU/RAM/GPU-vs-time plots")
    ap.add_argument("--audit-hashes", action="store_true",
                    help="Hash source, checkpoint and prediction outside the case profiler (default: off)")
    ap.set_defaults(overwrite=False)  # Never mix runs, including direct mode.
    args = ap.parse_args(argv)
    return _run_inference(args)


def _run_inference(args: argparse.Namespace) -> int:
    from utils.monitor import apply_thread_env, configure_device_env

    if args.num_threads < 1:
        raise SystemExit("--num-threads must be >= 1")

    configure_device_env(args.device, args.gpu_index)
    apply_thread_env(args.num_threads)

    import numpy as np
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    from nnunetv2.utilities.helpers import empty_cache

    from utils.csv_io import write_model_csv
    from utils.ct_inputs import discover_cases, load_gt, nninteractive_image
    from utils.device_memory import reset_cuda_peaks
    from utils.monitor import CaseProfiler, plot_case, write_json_atomic
    from utils.postprocess import finalize_and_save_predictions
    from utils.prompts import find_recist_slices, get_diameter_bbox, points_for_mode, scribble_plane, seed_all
    from utils.storage import IndependentPredictionWriter, sha256

    if args.device == "cpu" and torch.cuda.is_available():
        raise RuntimeError("CPU mode requested, but torch.cuda.is_available() is True.")

    seed_all()
    torch.manual_seed(2024)
    random.seed(2024)
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ckpt_dir = args.checkpoint.resolve()
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(
            f"nnInteractive checkpoint dir not found: {ckpt_dir}. Run scripts/download_weights.sh or pass --checkpoint."
        )
    if args.expect_model:
        plans_ds = json.loads((ckpt_dir / "plans.json").read_text()).get("dataset_name")
        if plans_ds != args.expect_model:
            raise RuntimeError(f"Checkpoint dataset_name is {plans_ds!r}, expected {args.expect_model!r}")

    fold = detect_fold(ckpt_dir)
    ckpt_weights = ckpt_dir / f"fold_{fold}" / "checkpoint_final.pth"
    if not ckpt_weights.is_file():
        raise FileNotFoundError(f"Missing nnInteractive fold weights: {ckpt_weights}")
    ckpt_sha = sha256(ckpt_weights) if args.audit_hashes else None

    has_pinned_memory = "use_pinned_memory" in inspect.signature(nnInteractiveInferenceSession.__init__).parameters
    has_interaction_bbox = "interaction_bbox" in inspect.signature(
        nnInteractiveInferenceSession.add_scribble_interaction
    ).parameters

    model_name = args.model_name or DEFAULT_MODEL_NAMES[args.prompt_mode]
    cases = discover_cases(args.input_dir, limit=args.limit, recursive=args.recursive)
    out_dir = (args.output_dir or Path("runs") / model_name).resolve()
    pred_dir = out_dir / "predictions"
    metrics_dir = out_dir / "metrics"
    plots_dir = out_dir / "plots"
    reserve_output(out_dir, cases)

    torch_device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    dataset_label = args.dataset or (args.input_dir.parent.name if args.input_dir.is_file() else args.input_dir.name)

    records: list[dict] = []
    failures = 0

    for idx, case_path in enumerate(cases):
        case_id = case_path.stem
        out_npz = pred_dir / case_path.name
        metrics_json = metrics_dir / f"{case_id}.metrics.json"
        if out_npz.exists() or metrics_json.exists():
            raise FileExistsError(f"Conflicting output for {case_id}: {out_dir}")
        source_sha = sha256(case_path) if args.audit_hashes else None

        reset_cuda_peaks(torch_device)
        session = None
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
                    session_kwargs = dict(
                        device=torch_device,
                        use_torch_compile=False,
                        verbose=False,
                        torch_n_threads=args.num_threads,
                        do_autozoom=True,
                        interactions_storage="auto",
                        enable_undo=True,
                        undo_levels=10,
                    )
                    if has_pinned_memory:
                        session_kwargs["use_pinned_memory"] = torch_device.type == "cuda"
                    session = nnInteractiveInferenceSession(**session_kwargs)
                    session.initialize_from_trained_model_folder(model_training_output_dir=str(ckpt_dir), use_fold=fold)

                # 2. Data load & decompression (excluded from total_model_time_load_infer_post_s)
                with profiler.phase("data_loading_time"):
                    with np.load(case_path, allow_pickle=False) as data:
                        if args.native_ct_only and not args.require_raw_hu:
                            from utils.eay_window import native_nn_ct
                            imgs = native_nn_ct(data, case_path)
                        else:
                            imgs = nninteractive_image(data, require_raw=args.require_raw_hu)
                        recist = np.asarray(data["recist"])
                        spacing = np.asarray(data["spacing"])
                        gts, _ = load_gt(data, "auto", case_path.name)

                # 3. Preprocessing + session image setup + RECIST prompt extraction (excluded from total_model_time_load_infer_post_s)
                with profiler.phase("image_preprocessing_time"):
                    session.set_image(imgs[None].astype(np.float32))
                    session.set_target_buffer(torch.zeros(imgs.shape, dtype=torch.uint8, device="cpu"))
                    if hasattr(session, "_finish_preprocessing_and_initialize_interactions"):
                        session._finish_preprocessing_and_initialize_interactions()

                    slices_by_label = find_recist_slices(recist)
                    prepared_prompts: list[tuple[int, int, Any]] = []
                    for lab, z_indices in slices_by_label.items():
                        z_mid = z_indices[0]
                        slice_mask = recist[z_mid] == lab
                        slice_2d = slice_mask.astype(np.uint8)
                        if args.prompt_mode == "box":
                            payload: Any = [int(v) for v in get_diameter_bbox(slice_2d)]
                        elif args.prompt_mode == "line":
                            plane = scribble_plane(
                                slice_mask,
                                session.preferred_scribble_thickness,
                                stroke=args.scribble_stroke,
                                inset=args.scribble_inset,
                            )
                            if has_interaction_bbox:
                                ys, xs = np.nonzero(plane)
                                y0, y1 = int(ys.min()), int(ys.max()) + 1
                                x0, x1 = int(xs.min()), int(xs.max()) + 1
                                crop = np.ascontiguousarray(plane[None, y0:y1, x0:x1].astype(np.uint8))
                                payload = ("crop", crop, [[z_mid, z_mid + 1], [y0, y1], [x0, x1]])
                            else:
                                payload = ("plane", plane)
                        else:
                            payload = points_for_mode(slice_2d, args.prompt_mode)
                        prepared_prompts.append((lab, z_mid, payload))

                metadata = {
                    "dataset": dataset_label,
                    "case_id": case_id,
                    "model_name": model_name,
                    "prompt_mode": args.prompt_mode,
                    "device": args.device,
                    "postprocess": "none",
                    "source_npz": str(case_path),
                    "source_sha256": source_sha,
                    "checkpoint_path": str(ckpt_weights),
                    "checkpoint_sha256": ckpt_sha,
                }

                with IndependentPredictionWriter(
                    shape=imgs.shape,
                    recist=recist,
                    spacing=spacing,
                    gt=gts,
                    metadata=metadata,
                    scratch=args.scratch,
                ) as writer:
                    # 4. Pure model inference (counted in total_model_time_load_infer_post_s)
                    with profiler.phase("model_inference_time"):
                        for lab, z_mid, payload in prepared_prompts:
                            with profiler.lesion_inference(lab):
                                session.reset_interactions()
                                if args.prompt_mode == "box":
                                    x_min, y_min, x_max, y_max = payload
                                    session.add_bbox_interaction(
                                        [[z_mid, z_mid + 1], [y_min, y_max + 1], [x_min, x_max + 1]],
                                        include_interaction=True,
                                    )
                                elif args.prompt_mode == "line":
                                    kind = payload[0]
                                    if kind == "crop":
                                        _, crop, interaction_bbox = payload
                                        session.add_scribble_interaction(
                                            crop,
                                            include_interaction=True,
                                            interaction_bbox=interaction_bbox,
                                        )
                                    else:
                                        _, plane = payload
                                        svol = np.zeros(recist.shape, dtype=np.uint8)
                                        svol[z_mid] = plane
                                        session.add_scribble_interaction(svol, include_interaction=True)
                                else:
                                    pts_xy = payload
                                    if args.interaction == "progressive":
                                        for px, py in pts_xy:
                                            session.add_point_interaction((z_mid, int(py), int(px)), include_interaction=True)
                                    else:
                                        order = list(range(len(pts_xy)))
                                        order = order[1:] + order[:1]
                                        for i in order:
                                            px, py = pts_xy[i]
                                            session.add_point_interaction(
                                                (z_mid, int(py), int(px)),
                                                include_interaction=True,
                                                run_prediction=(i == 0),
                                            )

                                writer.mark_attempted(lab)
                                writer.write_volume(lab, session.target_buffer.cpu().numpy() > 0)

                    # 5. Save final NPZ
                    receipt = finalize_and_save_predictions(
                        writer,
                        out_npz,
                        profiler=profiler,
                        postprocess="none",
                        overwrite=args.overwrite,
                        scratch=args.scratch,
                    )

                del session
                session = None
                gc.collect()
                if torch_device.type == "cuda":
                    empty_cache(torch_device)

                record = profiler.finalize(
                    use_ru_maxrss=(idx == 0),
                    extra_metadata={
                        "dataset": dataset_label,
                        "case_id": case_id,
                        "model_name": model_name,
                        "device": args.device,
                        "postprocess": "none",
                        "num_threads": int(torch.get_num_threads()),
                        "n_lesions": len(receipt["instance_ids"]),
                        "shape_zyx": list(imgs.shape),
                        "spacing_xyz": [float(s) for s in spacing],
                        "rows": receipt["rows"],
                        "status": "ok",
                        "error": "",
                    },
                )
            except BaseException as exc:
                failures += 1
                if session is not None:
                    del session
                gc.collect()
                record = profiler.finalize(
                    use_ru_maxrss=(idx == 0),
                    extra_metadata={
                        "dataset": dataset_label,
                        "case_id": case_id,
                        "model_name": model_name,
                        "device": args.device,
                        "postprocess": "none",
                        "num_threads": int(torch.get_num_threads()),
                        "rows": [],
                        "status": "failed(exception)",
                        "error": repr(exc),
                    },
                )

        assert record is not None
        if record["status"] == "ok":
            record.update(source_sha256=source_sha, checkpoint_sha256=ckpt_sha,
                          output_sha256=sha256(out_npz) if args.audit_hashes else None)
        write_json_atomic(metrics_json, record)
        if args.plots:
            plot_case(record, plots_dir)
        records.append(record)
        m = record["metrics"]
        print(
            f"[{idx + 1}/{len(cases)}] {model_name} | {case_id} | {record['status']} | "
            f"model_time={m['total_model_time_load_infer_post_s']:.3f}s | end_to_end={m['total_end_to_end_time_including_io_s']:.3f}s | "
            f"MaxRAM={m['MaxRAM_MB']:.1f}MB"
        )

    csv_path = write_model_csv(records, out_dir)
    print(f"Saved: {csv_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
