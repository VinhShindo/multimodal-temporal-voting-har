"""Run continuous inference on prepared sessions using a feature-fusion checkpoint."""
import argparse
import csv as _csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.run_logger import RunLogger, Timer
from src.inference.predictor import ContinuousPredictor
from src.inference.continuous_runner import (
    has_existing_output_session,
    run_continuous,
    select_sessions_by_source_split,
)


def check_training_overlap(session_dir, predictor, manifest_root, log_fn):
    metadata = json.loads(
        (Path(session_dir) / "metadata.json").read_text(encoding="utf-8")
    )
    overlap = {}
    for modality in predictor.models:
        manifest = getattr(predictor, "training_manifest", None)
        if manifest is None or not manifest.is_file():
            manifest = (
                Path(manifest_root)
                / predictor.protocol
                / modality
                / "train.csv"
            )
        if not manifest.is_file():
            overlap[modality] = None
            log_fn(f"  WARNING: cannot audit training overlap; missing {manifest}")
            continue
        matching_rows = 0
        with manifest.open(newline="", encoding="utf-8") as stream:
            for row in _csv.DictReader(stream):
                if (
                    row.get("subject") != metadata.get("subject")
                    or row.get("scene") != metadata.get("scene")
                    or row.get("session") != metadata.get("session")
                ):
                    continue
                camera = row.get("cam", row.get("camera"))
                if camera and camera != metadata.get("camera"):
                    continue
                matching_rows += 1
        overlap[modality] = matching_rows > 0
        if matching_rows:
            log_fn(
                f"  WARNING: {modality} checkpoint has {matching_rows} training "
                f"clip(s) from this recording group"
            )
    return overlap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default="data/processed/MMAct/continuous")
    ap.add_argument("--fusion-checkpoint", required=True)
    ap.add_argument(
        "--manifest-root",
        default="data/processed/MMAct/manifests/protocols",
    )
    ap.add_argument("--classes-cfg", default=None)
    ap.add_argument("--imu-data-cfg", default=None)
    ap.add_argument("--rgb-data-cfg", default=None)
    ap.add_argument("--window-sec", type=float, default=None)
    ap.add_argument("--step-sec", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--imu-hz", type=float, default=50.0)
    ap.add_argument("--smooth-kernel", type=int, default=None)
    ap.add_argument("--t-avg", type=float, default=None)
    ap.add_argument("--min-duration", type=float, default=None)
    ap.add_argument("--conf-threshold", type=float, default=None)
    ap.add_argument("--boundary-threshold", type=float, default=None)
    ap.add_argument("--boundary-refine-tolerance", type=float, default=None)
    ap.add_argument("--calibration-json", default=None)
    ap.add_argument("--session-ids", nargs="+", default=None)
    ap.add_argument(
        "--source-split",
        choices=("train", "val", "all"),
        default="val",
        help="Select source sessions; defaults to validation to avoid train leakage",
    )
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument(
        "--reverse-order",
        action="store_true",
        help="Process sessions in reverse name order",
    )
    ap.add_argument(
        "--stop-if-output-exists",
        default=None,
        help="Stop before a session whose output directory exists under this run",
    )
    ap.add_argument(
        "--stop-if-active-log",
        default=None,
        help="Also stop before the session currently in progress in this run log",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer")
    calibration = {}
    if args.calibration_json:
        calibration_path = Path(args.calibration_json)
        if not calibration_path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {calibration_path}")
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        if calibration.get("has_background") is not True:
            raise ValueError(
                f"Calibration file does not confirm background samples: "
                f"{calibration_path}"
            )

    settings = {
        "window_sec": args.window_sec if args.window_sec is not None
        else calibration.get("window_sec", 5.0),
        "step_sec": args.step_sec if args.step_sec is not None
        else calibration.get("step_sec", 0.5),
        "smooth_kernel": args.smooth_kernel if args.smooth_kernel is not None
        else calibration.get("smooth_kernel", 5),
        "t_avg": args.t_avg if args.t_avg is not None
        else calibration.get("t_avg", 0.8),
        "min_duration": args.min_duration if args.min_duration is not None
        else calibration.get("min_duration", 0.3),
        "conf_threshold": args.conf_threshold if args.conf_threshold is not None
        else calibration.get("conf_threshold", 0.0),
        "boundary_threshold": (
            args.boundary_threshold if args.boundary_threshold is not None
            else calibration.get("boundary_threshold", 0.5)
        ),
        "boundary_refine_tolerance": (
            args.boundary_refine_tolerance
            if args.boundary_refine_tolerance is not None
            else calibration.get("boundary_refine_tolerance", 0.3)
        ),
    }
    if settings["window_sec"] <= 0 or settings["step_sec"] <= 0:
        raise ValueError("Window and step durations must be positive")
    if not 0 <= settings["conf_threshold"] <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1")
    if not 0 <= settings["boundary_threshold"] <= 1:
        raise ValueError("Boundary threshold must be between 0 and 1")
    if settings["boundary_refine_tolerance"] < 0:
        raise ValueError("Boundary refinement tolerance cannot be negative")

    cfg = {
        "sessions_root": args.sessions_root,
        "source_split": args.source_split,
        **settings,
        "boundary_source": "trained_ftmt_boundary_head",
        "batch_size": args.batch_size,
        "reverse_order": args.reverse_order,
        "fusion_checkpoint": str(Path(args.fusion_checkpoint).resolve()),
    }
    run = RunLogger("continuous", config=cfg, tag=args.tag)
    run.info("=" * 70)
    run.info(f"  CONTINUOUS — {run.run_name}")
    run.info("=" * 70)
    run.info(f"  Sessions:  {args.sessions_root}")
    run.info(f"  Source split: {args.source_split}")
    run.info(f"  Window:    {settings['window_sec']}s × {settings['step_sec']}s")
    run.info(f"  Batch size: {args.batch_size}")
    run.info(f"  Reverse session order: {args.reverse_order}")
    run.info(f"  Boundary source: trained FTMT head")
    run.info(f"  Boundary score threshold: {settings['boundary_threshold']}")
    run.info(f"  Background confidence threshold: {settings['conf_threshold']}")
    run.info(
        "  Boundary refinement tolerance: "
        f"{settings['boundary_refine_tolerance']}s"
    )
    run.info(f"  Run dir:   {run.path}")
    run.info("")

    run.info("Loading models...")
    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor_kwargs = {"manifest_root": args.manifest_root}
    if args.classes_cfg:
        predictor_kwargs["classes_path"] = args.classes_cfg
    if args.imu_data_cfg:
        predictor_kwargs["imu_config_path"] = args.imu_data_cfg
    if args.rgb_data_cfg:
        predictor_kwargs["rgb_config_path"] = args.rgb_data_cfg
    predictor = ContinuousPredictor.from_fusion_checkpoint(
        args.fusion_checkpoint,
        device=device,
        **predictor_kwargs,
    )
    class_names = predictor.class_names
    run.info(f"  Checkpoint protocol: {predictor.protocol}")
    run.info(f"  Inference device: {device}")
    run.info(f"  Fusion checkpoint: {args.fusion_checkpoint}")
    for modality in predictor.models:
        run.info(
            f"  {modality}: {predictor.models[modality]['run_dir']}"
        )
    run.info("")
    (run.path / "model_selection.json").write_text(
        json.dumps({
            "source": "feature_fusion_checkpoint",
            "fusion_checkpoint": str(Path(args.fusion_checkpoint).resolve()),
            "protocol": predictor.protocol,
            "fusion": predictor.fusion_metadata,
            "run_dirs": {
                modality: str(predictor.models[modality]["run_dir"])
                for modality in predictor.models
            },
        }, indent=2),
        encoding="utf-8",
    )

    sessions_root = Path(args.sessions_root)
    if not sessions_root.is_dir():
        raise FileNotFoundError(f"Sessions directory not found: {sessions_root}")
    session_dirs = sorted([
        d for d in sessions_root.iterdir()
        if d.is_dir()
        and (
            (d / "video.mp4").is_file()
            or ((d / "segments.csv").is_file() and (d / "metadata.json").is_file())
        )
    ])
    session_dirs = select_sessions_by_source_split(
        session_dirs, args.source_split
    )
    if args.session_ids:
        selected = {directory.name: directory for directory in session_dirs}
        missing = set(args.session_ids) - set(selected)
        if missing:
            raise FileNotFoundError(
                f"Requested prepared sessions not found under {sessions_root}: "
                f"{sorted(missing)}"
            )
        session_dirs = [selected[session_id] for session_id in args.session_ids]
    if args.reverse_order:
        session_dirs.reverse()
    if args.max_sessions:
        session_dirs = session_dirs[:args.max_sessions]
    run.info(f"Sessions: {len(session_dirs)}\n")

    all_results = {}
    stopped_on_existing_output = False
    for sdir in session_dirs:
        if (
            (args.stop_if_output_exists or args.stop_if_active_log)
            and has_existing_output_session(
                sdir,
                args.stop_if_output_exists,
                active_log=args.stop_if_active_log,
            )
        ):
            run.info(
                f"  STOP: output for {sdir.name} already exists in "
                "the other run or it is currently active there; "
                "stopping before inference"
            )
            stopped_on_existing_output = True
            break

        run.info("=" * 70)
        run.info(f"  {sdir.name}")
        run.info("=" * 70)
        overlap = check_training_overlap(
            sdir, predictor, args.manifest_root, run.info
        )
        with Timer() as t:
            res = run_continuous(
                session_dir=sdir, predictor=predictor, class_names=class_names,
                window_sec=settings["window_sec"], step_sec=settings["step_sec"],
                fps=args.fps, imu_hz=args.imu_hz,
                smooth_kernel=settings["smooth_kernel"],
                t_avg=settings["t_avg"], min_duration=settings["min_duration"],
                conf_threshold=settings["conf_threshold"],
                boundary_threshold=settings["boundary_threshold"],
                boundary_refine_tolerance=settings["boundary_refine_tolerance"],
                log_fn=run.info,
                batch_size=args.batch_size,
            )

        run.info(f"  → {len(res['segments_final'])} segments  ({t.elapsed_str})")

        out_dir = run.path / sdir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        with open(out_dir / "windows.csv", "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["window_id", "start", "end", "token_count"])
            for p in res["windows"]:
                w.writerow([
                    p["window_id"], p["start"], p["end"], p["token_count"]
                ])
        np.save(out_dir / "token_probs.npy", res["token_probabilities"])
        np.save(out_dir / "boundary_probs.npy", res["boundary_probabilities"])
        np.save(out_dir / "frame_probs.npy", res["frame_probabilities"])
        np.save(out_dir / "frame_coverage.npy", res["covered_frames"])

        with open(out_dir / "segments.csv", "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["start", "end", "class_id", "class_name", "confidence"])
            for s in res["segments_final"]:
                w.writerow([s.start, s.end, s.class_id, s.class_name, s.confidence])

        with open(out_dir / "boundaries.json", "w", encoding="utf-8") as f:
            json.dump({"predicted": res["boundaries"]}, f, indent=2)

        with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(res["metadata"], f, indent=2)

        all_results[sdir.name] = {
            "n_windows": len(res["windows"]),
            "n_boundaries": len(res["boundaries"]),
            "n_segments_raw": len(res["segments_raw"]),
            "n_segments_final": len(res["segments_final"]),
            "duration": res["duration"],
            "checkpoint_protocol": predictor.protocol,
            "checkpoint_run_dirs": {
                modality: str(predictor.models[modality]["run_dir"])
                for modality in predictor.models
            },
            "checkpoint_training_overlap": overlap,
            "video_endpoint_fallbacks": res["video_endpoint_fallbacks"],
            "missing_modality_windows": res["missing_modality_windows"],
            "missing_imu_windows": res["missing_imu_windows"],
            "ignored_annotation_segments": res["metadata"].get(
                "num_ignored_annotation_segments", 0
            ),
        }

    (run.path / "all_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8")
    run.info("")
    run.info("=" * 70)
    if stopped_on_existing_output:
        run.info(
            f"  STOPPED at overlapping session. "
            f"{len(all_results)} sessions completed before the stop."
        )
    else:
        run.info(f"  DONE. {len(all_results)}/{len(session_dirs)} sessions OK")
    run.info(f"  Run dir: {run.path}")


if __name__ == "__main__":
    main()