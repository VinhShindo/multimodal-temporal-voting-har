"""Prepare subject-disjoint CWV-HAR validation sessions for continuous inference."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cwv_har import align_imu_recording, split_for_session
from src.data.processing.skeleton_processor import SkeletonProcessor


DATASET_ROOT = REPO_ROOT / "data" / "CWV-HAR"
OUTPUT_ROOT = DATASET_ROOT / "continuous_val"
ANNOTATION_FIELDS = ("start_sec", "end_sec", "label", "class_id")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_annotations(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv_rows(path)
    required = {"timestamp_utc_ms", "ax", "ay", "az"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} lacks required IMU columns {sorted(required)}")
    timestamps, values = [], []
    for row in rows:
        if row.get("imu_ok", "1") not in {"1", "1.0", "true", "True"}:
            continue
        try:
            timestamps.append(int(row["timestamp_utc_ms"]))
            values.append([float(row[axis]) for axis in ("ax", "ay", "az")])
        except (ValueError, KeyError):
            continue
    return np.asarray(timestamps, dtype=np.int64), np.asarray(values, dtype=np.float32)


def session_paths(subject: str, session: str) -> dict[str, Path]:
    name = f"{subject}_{session}"
    raw = DATASET_ROOT / "data" / "raw" / subject / session
    processed = DATASET_ROOT / "data" / "processed" / subject / session
    return {
        "video": raw / "video" / f"{name}.mp4",
        "video_frames": raw / "video" / f"{name}_frames.csv",
        "imu": raw / "imu" / f"{name}_imu.csv",
        "pose": processed / "skeleton" / f"{name}_pose.json",
        "pose_frames": processed / "skeleton" / f"{name}_pose_frames.csv",
    }


def _ensure_video_link(source: Path, target: Path) -> None:
    source = source.resolve()
    if target.is_symlink() and target.resolve() == source:
        return
    if target.exists():
        raise FileExistsError(f"Refusing to replace existing file: {target}")
    target.symlink_to(source)


def prepare() -> int:
    annotations = read_csv_rows(DATASET_ROOT / "annotations_valid.csv")
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        if split_for_session(row["subject_id"], row["session_id"]) == "val":
            grouped[(row["subject_id"], row["session_id"])].append(row)
    if len(grouped) != 4:
        raise ValueError(f"Expected 4 validation sessions, found {len(grouped)}")

    processor = SkeletonProcessor()
    prepared = 0
    for (subject, session), session_annotations in sorted(grouped.items()):
        paths = session_paths(subject, session)
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing CWV {name} input: {path}")

        frame_rows = read_csv_rows(paths["video_frames"])
        frame_ids = np.asarray(
            [int(row["frame_idx"]) for row in frame_rows], dtype=np.int64
        )
        video_timestamps = np.asarray(
            [int(row["timestamp_utc_ms"]) for row in frame_rows], dtype=np.int64
        )
        if not len(frame_ids) or not np.array_equal(
            frame_ids, np.arange(len(frame_ids), dtype=np.int64)
        ):
            raise ValueError(f"Non-contiguous video frames for {subject}/{session}")

        capture = cv2.VideoCapture(str(paths["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {paths['video']}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if fps <= 0 or total_frames != len(frame_ids):
            raise ValueError(
                f"Video metadata mismatch for {subject}/{session}: "
                f"frames={total_frames}/{len(frame_ids)}, fps={fps}"
            )

        pose_rows = read_csv_rows(paths["pose_frames"])
        pose_timestamps = np.asarray(
            [int(row["timestamp_utc_ms"]) for row in pose_rows], dtype=np.int64
        )
        if not np.array_equal(video_timestamps, pose_timestamps):
            raise ValueError(f"Pose/video timestamps differ for {subject}/{session}")
        raw_pose = processor.load_pose_json(paths["pose"])
        skeleton = processor.normalize(raw_pose) if raw_pose is not None else None
        if skeleton is None or len(skeleton) != total_frames:
            raise ValueError(f"Cannot normalize full-session pose for {subject}/{session}")

        imu_timestamps, imu_values = read_imu(paths["imu"])
        imu, imu_valid_mask, imu_stats = align_imu_recording(
            imu_timestamps,
            imu_values,
            int(video_timestamps[0]),
            total_frames,
            fps,
        )
        duration = total_frames / fps
        video_start_ms = int(video_timestamps[0])
        output_dir = OUTPUT_ROOT / f"{subject}_{session}"
        required = (
            output_dir / "video.mp4",
            output_dir / "skeleton.npy",
            output_dir / "imu.npy",
            output_dir / "imu_valid_mask.npy",
            output_dir / "annotation.csv",
            output_dir / "metadata.json",
        )
        if all(path.exists() for path in required):
            print(f"Already prepared: {subject}/{session}")
            continue
        if any(path.exists() for path in required):
            raise FileExistsError(
                f"Partial continuous output exists for {subject}/{session}: "
                f"{output_dir}"
            )

        annotation_rows = []
        for annotation in session_annotations:
            start = max(
                0.0, (int(annotation["start_utc_ms"]) - video_start_ms) / 1000.0
            )
            end = min(
                duration, (int(annotation["end_utc_ms"]) - video_start_ms) / 1000.0
            )
            if end <= start:
                raise ValueError(
                    f"Annotation falls outside video: "
                    f"{subject}/{session}/{annotation['instance_id']}"
                )
            annotation_rows.append({
                "start_sec": f"{start:.6f}",
                "end_sec": f"{end:.6f}",
                "label": annotation["class_name"],
                "class_id": str(int(annotation["class_id"])),
            })

        output_dir.mkdir(parents=True, exist_ok=True)
        _ensure_video_link(paths["video"], output_dir / "video.mp4")
        np.save(output_dir / "skeleton.npy", skeleton.astype(np.float32))
        np.save(output_dir / "imu.npy", imu)
        np.save(output_dir / "imu_valid_mask.npy", imu_valid_mask)
        write_annotations(output_dir / "annotation.csv", annotation_rows)
        metadata = {
            "source_dataset": "CWV-HAR",
            "source_video": str(paths["video"].resolve()),
            "subject": subject,
            "scene": session_annotations[0].get("group", "default"),
            "session": session,
            "duration_sec": duration,
            "fps": fps,
            "num_frames": total_frames,
            "skeleton_format": "normalized_coco17_xy_confidence",
            "num_annotation_segments": len(annotation_rows),
            "imu_format": "raw_xyz",
            "imu_stats": imu_stats,
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        prepared += 1
        print(
            f"Prepared {subject}/{session}: {len(annotation_rows)} annotations, "
            f"{total_frames} frames, {len(imu)} IMU samples"
        )

    print(f"Continuous validation sessions prepared: {prepared}")
    return len(grouped)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()


if __name__ == "__main__":
    main()
