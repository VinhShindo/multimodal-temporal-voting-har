"""Create clip-level CWV-HAR manifests and modality arrays for training."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cwv_har import (
    frame_bounds,
    resample_imu_window,
    sample_frame_indices,
    split_for_session,
)
from src.data.processing.skeleton_processor import SkeletonProcessor
from src.data.rgb.dataset import resize_center_crop


DATASET_ROOT = REPO_ROOT / "data" / "CWV-HAR"
MANIFEST_ROOT = DATASET_ROOT / "manifests" / "x_view"
CLASS_CONFIG = REPO_ROOT / "configs" / "cwv_har" / "classes.yaml"
RGB_FRAMES = 16
RGB_SIZE = 224
IMU_HZ = 50.0
MANIFEST_FIELDS = (
    "clip_id", "subject", "scene", "session", "action", "class_id",
    "class_name", "instance_id", "start_utc_ms", "end_utc_ms",
    "skeleton_path", "imu_path", "rgb_path", "rgb_cache_path",
)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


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


def _session_times(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    frame_ids = np.asarray([int(row["frame_idx"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray(
        [int(row["timestamp_utc_ms"]) for row in rows], dtype=np.int64
    )
    if frame_ids.size == 0 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("Video frame indices must be non-empty and increasing")
    if not np.array_equal(frame_ids, np.arange(frame_ids.size, dtype=np.int64)):
        raise ValueError("Video frame indices must be contiguous and zero-based")
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("Video frame timestamps must be sorted")
    return frame_ids, timestamps


def _read_imu(path: Path) -> tuple[np.ndarray, np.ndarray]:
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


def _save_array(path: Path, array: np.ndarray, force: bool) -> None:
    if force or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)


def _extract_rgb_caches(
    video_path: Path,
    frame_ids: np.ndarray,
    requests: dict[int, list[tuple[str, int]]],
    clip_arrays: dict[str, np.ndarray],
    output_paths: dict[str, Path],
    force: bool,
) -> None:
    if not requests:
        return
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing CWV video: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open CWV video: {video_path}")
    try:
        video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        max_frame = max(requests)
        if max_frame >= video_length:
            raise ValueError(
                f"Requested frame {max_frame}, but {video_path} has "
                f"{video_length} frames"
            )
        frame_id_to_requests: dict[int, list[tuple[str, int]]] = defaultdict(list)
        for requested_position, locations in requests.items():
            frame_id = int(frame_ids[requested_position])
            frame_id_to_requests[frame_id].extend(locations)

        wanted = sorted(frame_id_to_requests)
        assigned = {
            clip_id: np.zeros(RGB_FRAMES, dtype=bool)
            for clip_id in clip_arrays
        }
        wanted_cursor = 0
        for frame_id in range(wanted[-1] + 1):
            ok, frame_bgr = cap.read()
            if not ok:
                raise RuntimeError(
                    f"Could not decode frame {frame_id} from {video_path}"
                )
            if frame_id != wanted[wanted_cursor]:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resized = resize_center_crop(frame_rgb, size=RGB_SIZE)
            for clip_id, clip_position in frame_id_to_requests[frame_id]:
                clip_arrays[clip_id][clip_position] = resized
                assigned[clip_id][clip_position] = True
            wanted_cursor += 1
            if wanted_cursor == len(wanted):
                break

        for clip_id, frames in clip_arrays.items():
            if not assigned[clip_id].all():
                raise RuntimeError(f"RGB cache was not completely populated: {clip_id}")
            _save_array(output_paths[clip_id], frames, force)
    finally:
        cap.release()


def prepare(force: bool = False) -> dict[str, int]:
    annotations = read_csv_rows(DATASET_ROOT / "annotations_valid.csv")
    if not annotations:
        raise ValueError("No valid CWV-HAR annotations found")

    classes: dict[int, str] = {}
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for annotation in annotations:
        class_id = int(annotation["class_id"])
        class_name = annotation["class_name"]
        if class_id in classes and classes[class_id] != class_name:
            raise ValueError(f"Conflicting class names for class_id={class_id}")
        classes[class_id] = class_name
        grouped[(annotation["subject_id"], annotation["session_id"])].append(
            annotation
        )

    expected_classes = {
        int(key): value
        for key, value in _load_class_config().items()
    }
    if classes != expected_classes:
        raise ValueError(
            "annotations_valid.csv class mapping differs from "
            f"{CLASS_CONFIG}: annotations={classes}, config={expected_classes}"
        )

    output_rows: dict[str, list[dict[str, str]]] = {"train": [], "val": []}
    skeleton_processor = SkeletonProcessor()
    for (subject, session), session_annotations in sorted(grouped.items()):
        split = split_for_session(subject, session)
        if split is None:
            print(f"Excluding QC-failed session: {subject}/{session}")
            continue

        paths = session_paths(subject, session)
        for key, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing CWV {key} input: {path}")

        video_rows = read_csv_rows(paths["video_frames"])
        frame_ids, video_timestamps = _session_times(video_rows)
        pose_rows = read_csv_rows(paths["pose_frames"])
        _, pose_timestamps = _session_times(pose_rows)
        if len(pose_timestamps) != len(video_timestamps):
            raise ValueError(
                f"Pose/video frame count mismatch for {subject}/{session}"
            )
        if not np.array_equal(video_timestamps, pose_timestamps):
            raise ValueError(
                f"Pose/video timestamps differ for {subject}/{session}"
            )

        raw_pose = skeleton_processor.load_pose_json(paths["pose"])
        normalized_pose = (
            skeleton_processor.normalize(raw_pose) if raw_pose is not None else None
        )
        if normalized_pose is None or len(normalized_pose) != len(frame_ids):
            raise ValueError(f"Could not normalize complete pose: {subject}/{session}")

        imu_timestamps, imu_values = _read_imu(paths["imu"])
        frame_requests: dict[int, list[tuple[str, int]]] = defaultdict(list)
        session_clip_arrays: dict[str, np.ndarray] = {}
        session_rgb_paths: dict[str, Path] = {}

        for annotation in session_annotations:
            start_ms = int(annotation["start_utc_ms"])
            end_ms = int(annotation["end_utc_ms"])
            start, end = frame_bounds(video_timestamps, start_ms, end_ms)
            clip_id = (
                f"{subject}_{session}_{annotation['instance_id']}_"
                f"class{int(annotation['class_id']):02d}"
            )
            skeleton_path = (
                DATASET_ROOT / "derived" / "skeleton" / f"{clip_id}.npy"
            )
            imu_path = DATASET_ROOT / "derived" / "imu" / f"{clip_id}.npy"
            rgb_path = DATASET_ROOT / "derived" / "rgb" / f"{clip_id}.npy"

            pose_clip = normalized_pose[start:end]
            if len(pose_clip) < 5:
                raise ValueError(f"Too few pose frames in {clip_id}: {len(pose_clip)}")
            _save_array(skeleton_path, pose_clip.astype(np.float32), force)

            imu_clip = resample_imu_window(
                imu_timestamps, imu_values, start_ms, end_ms, target_hz=IMU_HZ
            )
            _save_array(imu_path, imu_clip, force)

            row = {
                "clip_id": clip_id,
                "subject": subject,
                "scene": annotation.get("group", "default"),
                "session": session,
                "action": clip_id,
                "class_id": str(int(annotation["class_id"])),
                "class_name": annotation["class_name"],
                "instance_id": annotation["instance_id"],
                "start_utc_ms": str(start_ms),
                "end_utc_ms": str(end_ms),
                "skeleton_path": str(skeleton_path.resolve()),
                "imu_path": str(imu_path.resolve()),
                "rgb_path": str(paths["video"].resolve()),
                "rgb_cache_path": str(rgb_path.resolve()),
            }
            output_rows[split].append(row)

            if force or not rgb_path.is_file():
                indices = sample_frame_indices(start, end, RGB_FRAMES)
                session_clip_arrays[clip_id] = np.empty(
                    (RGB_FRAMES, RGB_SIZE, RGB_SIZE, 3), dtype=np.uint8
                )
                session_rgb_paths[clip_id] = rgb_path
                for position, frame_index in enumerate(indices):
                    frame_requests[int(frame_index)].append((clip_id, position))

        _extract_rgb_caches(
            paths["video"],
            frame_ids,
            frame_requests,
            session_clip_arrays,
            session_rgb_paths,
            force,
        )
        print(
            f"Prepared {subject}/{session}: {len(session_annotations)} "
            f"annotated clips ({split})"
        )

    if len(output_rows["val"]) != 80 or len(output_rows["train"]) != 700:
        raise ValueError(
            "Unexpected CWV-HAR split sizes: "
            f"train={len(output_rows['train'])}, val={len(output_rows['val'])}; "
            "expected train=700 and val=80 after excluding subject_020/session_03"
        )
    val_class_counts = {
        class_id: sum(int(row["class_id"]) == class_id for row in output_rows["val"])
        for class_id in classes
    }
    if set(val_class_counts.values()) != {4}:
        raise ValueError(f"Validation is not class-balanced: {val_class_counts}")

    for modality in ("skeleton", "imu", "rgb"):
        for split in ("train", "val"):
            write_csv(
                MANIFEST_ROOT / modality / f"{split}.csv",
                output_rows[split],
            )
    print(
        f"Manifests ready: train={len(output_rows['train'])}, "
        f"val={len(output_rows['val'])}, classes={len(classes)}"
    )
    return {split: len(rows) for split, rows in output_rows.items()}


def _load_class_config() -> dict[int, str]:
    with CLASS_CONFIG.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    return {int(class_id): name for class_id, name in config["classes"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate all derived clip arrays, including existing RGB caches",
    )
    args = parser.parse_args()
    prepare(force=args.force)


if __name__ == "__main__":
    main()
