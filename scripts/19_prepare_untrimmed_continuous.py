#!/usr/bin/env python3
"""Prepare raw MMAct untrimmed recordings for three-modal inference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.untrimmed_continuous import (
    align_sensor_to_video,
    load_class_mapping,
    read_annotation_segments,
    read_sensor_csvs,
    read_xsession_split,
)
from src.data.processing.skeleton_processor import SkeletonProcessor

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument(
        "--raw-root", type=Path, default=ROOT / "data/raw/untrimmed"
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "data/processed/MMAct/continuous"
    )
    parser.add_argument("--classes", type=Path, default=ROOT / "configs/classes_mmact.yaml")
    parser.add_argument("--cameras", nargs="+", default=["cam1", "cam2", "cam3"])
    parser.add_argument("--subjects", nargs="*")
    parser.add_argument("--scenes", nargs="*")
    parser.add_argument("--sessions", nargs="*")
    parser.add_argument("--sensor-type", default="acc_watch_clip")
    parser.add_argument("--imu-hz", type=float, default=50.0)
    parser.add_argument("--pose-device", default=None)
    parser.add_argument("--pose-batch-size", type=int, default=1)
    parser.add_argument("--pose-score-threshold", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def probe_video(video_path: Path) -> tuple[int, float]:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    if frame_count <= 0 or fps <= 0:
        raise ValueError(
            f"Invalid video metadata for {video_path}: "
            f"frames={frame_count}, fps={fps}"
        )
    return frame_count, fps


def write_segments(path: Path, segments: list, include_class: bool) -> None:
    fields = ["start_sec", "end_sec", "label"]
    if include_class:
        fields.append("class_id")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for segment in segments:
            row = {
                "start_sec": f"{segment.start_sec:.6f}",
                "end_sec": f"{segment.end_sec:.6f}",
                "label": segment.label,
            }
            if include_class:
                row["class_id"] = segment.class_id
            writer.writerow(row)


def summarize_ignored(segments: list) -> tuple[dict[str, int], dict[str, float]]:
    counts: dict[str, int] = {}
    seconds: dict[str, float] = {}
    for segment in segments:
        counts[segment.label] = counts.get(segment.label, 0) + 1
        seconds[segment.label] = (
            seconds.get(segment.label, 0.0) + segment.end_sec - segment.start_sec
        )
    return counts, seconds


def ensure_video_link(source: Path, target: Path, force: bool) -> None:
    source = source.resolve()
    if target.is_symlink():
        if target.resolve() == source:
            return
        if not force:
            raise FileExistsError(f"Video link points elsewhere: {target}")
        target.unlink()
    elif target.exists():
        raise FileExistsError(f"Refusing to replace non-symlink video: {target}")
    target.symlink_to(source)


def process_recording(
    recording,
    args: argparse.Namespace,
    class_names: list[str],
    class_to_id: dict[str, int],
    extractor,
) -> tuple[bool, str]:
    source_video = recording.video_path(args.raw_root)
    sensor_dir = recording.sensor_dir(args.raw_root, args.sensor_type)
    annotation_path = recording.annotation_path(args.raw_root)
    if not source_video.is_file():
        raise FileNotFoundError(f"Missing video: {source_video}")

    frame_count, fps = probe_video(source_video)
    duration = frame_count / fps
    split_duration = recording.duration_from_split
    if abs(duration - split_duration) > 3.0:
        raise ValueError(
            f"{source_video}: video duration {duration:.2f}s differs from "
            f"split interval {split_duration:.2f}s by more than 3s"
        )

    sensor_times, sensor_values, sensor_origin = read_sensor_csvs(sensor_dir)
    aligned_imu, imu_valid_mask, sensor_stats = align_sensor_to_video(
        sensor_times,
        sensor_values,
        sensor_origin,
        recording.start_time,
        duration,
        target_hz=args.imu_hz,
    )
    mapped, ignored = read_annotation_segments(
        annotation_path, recording.start_time, duration, class_to_id
    )
    ignored_counts, ignored_seconds = summarize_ignored(ignored)

    target_dir = args.output_root / recording.recording_id
    required = (
        target_dir / "video.mp4",
        target_dir / "skeleton.npy",
        target_dir / "skeleton_raw.npy",
        target_dir / "imu.npy",
        target_dir / "frames.csv",
        target_dir / "annotation.csv",
        target_dir / "metadata.json",
    )
    if all(path.exists() for path in required) and not args.force:
        return False, f"{recording.recording_id}: already prepared"
    if any(path.exists() for path in required) and not args.force:
        raise FileExistsError(
            f"Partial output exists for {recording.recording_id}; "
            "use --force to rebuild it"
        )

    if args.dry_run:
        return True, (
            f"{recording.recording_id}: {duration:.1f}s, {frame_count} frames, "
            f"{len(mapped)} mapped labels, {len(ignored)} excluded labels, "
            f"{len(aligned_imu)} IMU samples"
        )

    def report_pose_progress(completed: int, total: int, elapsed: float) -> None:
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = (total - completed) / rate if rate > 0 else float("inf")
        print(
            f"  {recording.recording_id}: pose {completed}/{total} frames "
            f"({rate:.2f} fps, ETA {remaining / 60:.1f} min)",
            flush=True,
        )

    keypoints, pose_stats = extractor.extract(
        source_video, progress_fn=report_pose_progress
    )
    if len(keypoints) != frame_count:
        duration = len(keypoints) / fps
        aligned_imu, imu_valid_mask, sensor_stats = align_sensor_to_video(
            sensor_times,
            sensor_values,
            sensor_origin,
            recording.start_time,
            duration,
            target_hz=args.imu_hz,
        )
        mapped, ignored = read_annotation_segments(
            annotation_path, recording.start_time, duration, class_to_id
        )
        ignored_counts, ignored_seconds = summarize_ignored(ignored)

    normalized_keypoints = SkeletonProcessor().normalize(keypoints)
    if normalized_keypoints is None:
        raise RuntimeError(
            f"No usable COCO-17 pose in {source_video}; "
            "hip and shoulder joints are required by the trained model"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    ensure_video_link(source_video, target_dir / "video.mp4", args.force)
    np.save(target_dir / "skeleton.npy", normalized_keypoints)
    np.save(target_dir / "skeleton_raw.npy", keypoints)
    np.save(target_dir / "imu.npy", aligned_imu)
    np.save(target_dir / "imu_valid_mask.npy", imu_valid_mask)
    with (target_dir / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame_idx", "time_sec"))
        writer.writerows(
            (index, f"{index / fps:.6f}") for index in range(len(keypoints))
        )
    write_segments(target_dir / "annotation.csv", mapped, include_class=True)
    if ignored:
        write_segments(
            target_dir / "ignored_annotation.csv", ignored, include_class=False
        )
    elif (target_dir / "ignored_annotation.csv").exists() and args.force:
        (target_dir / "ignored_annotation.csv").unlink()

    metadata = {
        "source_split": recording.split,
        "source_video": str(source_video.resolve()),
        "recording_id": recording.recording_id,
        "camera": recording.camera,
        "subject": recording.subject,
        "scene": recording.scene,
        "session": recording.session,
        "recording_start": recording.start_time.isoformat(),
        "recording_end": recording.end_time.isoformat(),
        "duration_sec": len(keypoints) / fps,
        "fps": fps,
        "skeleton_format": "normalized_coco17_xy_confidence",
        "skeleton_raw_file": "skeleton_raw.npy",
        "num_keypoints": 17,
        "num_annotation_segments": len(mapped),
        "num_ignored_annotation_segments": len(ignored),
        "ignored_annotation_label_counts": ignored_counts,
        "ignored_annotation_seconds_by_label": ignored_seconds,
        "class_names": class_names,
        "sensor_type": args.sensor_type,
        "imu_format": "raw_xyz",
        "imu_stats": sensor_stats,
        "imu_valid_mask_file": "imu_valid_mask.npy",
        "pose_stats": pose_stats,
    }
    (target_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return True, (
        f"{recording.recording_id}: prepared {len(keypoints)} frames; "
        f"excluded {len(ignored)} unmapped annotation segments"
    )


def main() -> int:
    args = parse_args()
    if not args.raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {args.raw_root}")
    if not args.classes.is_file():
        raise FileNotFoundError(f"Class list not found: {args.classes}")
    class_names, class_to_id = load_class_mapping(args.classes)
    recordings = read_xsession_split(
        args.raw_root,
        args.split,
        cameras=args.cameras,
        subjects=args.subjects,
        scenes=args.scenes,
        sessions=args.sessions,
    )
    if not recordings:
        raise ValueError("No recordings match the requested split filters")

    extractor = None
    if not args.dry_run:
        import torch
        from src.inference.pose_extractor import KeypointRCNNPoseExtractor

        device = args.pose_device or ("cuda" if torch.cuda.is_available() else "cpu")
        extractor = KeypointRCNNPoseExtractor(
            device=device,
            score_threshold=args.pose_score_threshold,
            batch_size=args.pose_batch_size,
        )

    if not args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
    prepared = 0
    skipped = 0
    failures = 0
    for recording in recordings:
        try:
            changed, message = process_recording(
                recording, args, class_names, class_to_id, extractor
            )
        except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as error:
            failures += 1
            print(f"ERROR {recording.recording_id}: {error}", file=sys.stderr)
            continue
        print(message)
        if changed:
            prepared += 1
        else:
            skipped += 1

    print(
        f"Finished: prepared_or_available={prepared}, skipped={skipped}, "
        f"errors={failures}, selected={len(recordings)}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
