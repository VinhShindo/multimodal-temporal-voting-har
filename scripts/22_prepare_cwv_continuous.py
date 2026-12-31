"""Prepare CWV-HAR train/validation bundles for continuous-window training."""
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
IGNORED_FIELDS = ("start_sec", "end_sec")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_annotations(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_ignored_annotations(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=IGNORED_FIELDS)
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


def read_frame_map(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = read_csv_rows(path)
    frame_ids = np.asarray([int(row["frame_idx"]) for row in rows], dtype=np.int64)
    timestamps = np.asarray(
        [int(row["timestamp_utc_ms"]) for row in rows], dtype=np.int64
    )
    if not len(frame_ids) or not np.array_equal(
        frame_ids, np.arange(len(frame_ids), dtype=np.int64)
    ):
        raise ValueError(f"Non-contiguous video frames in {path}")
    if np.any(np.diff(timestamps) < 0):
        raise ValueError(f"Unsorted video timestamps in {path}")
    return frame_ids, timestamps


def _ensure_video_link(source: Path, target: Path) -> None:
    source = source.resolve()
    if target.is_symlink() and target.resolve() == source:
        return
    if target.exists():
        raise FileExistsError(f"Refusing to replace existing file: {target}")
    target.symlink_to(source)


def _recording_specs(
    annotations: list[dict[str, str]],
    ignored_annotations: list[dict[str, str]],
    split: str,
) -> tuple[list[dict], set[tuple[str, str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    ignored_grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        grouped[(row["subject_id"], row["session_id"])].append(row)
    for row in ignored_annotations:
        ignored_grouped[(row["subject_id"], row["session_id"])].append(row)

    specs = []
    expected_annotation_keys = set()
    for (subject, session), rows in sorted(grouped.items()):
        source_split = split_for_session(subject, session)
        if source_split is None or (split != "all" and source_split != split):
            continue
        expected_annotation_keys.update(
            (subject, session, row["instance_id"]) for row in rows
        )

        if (subject, session) == ("subject_003", "session_01"):
            canonical = session_paths(subject, session)
            _, canonical_timestamps = read_frame_map(canonical["video_frames"])
            offset = 0
            part_sources = (
                (
                    "part1",
                    "session_01_1",
                    "subject_003_session_01_01.mp4",
                    "subject_003_session_01_frames.csv",
                ),
                (
                    "part2",
                    "session_01",
                    "subject_003_session_01.mp4",
                    "subject_003_session_01_frames.csv",
                ),
            )
            for part, source_session, video_name, frame_map_name in part_sources:
                source_root = (
                    DATASET_ROOT / "source_originals" / subject / source_session
                )
                paths = {
                    "video": source_root / "video" / video_name,
                    "video_frames": source_root / "video" / frame_map_name,
                    "imu": source_root / "imu" / "subject_003_session_01_imu.csv",
                    "pose": canonical["pose"],
                    "pose_frames": canonical["pose_frames"],
                }
                _, part_timestamps = read_frame_map(paths["video_frames"])
                end = offset + len(part_timestamps)
                if not np.array_equal(
                    canonical_timestamps[offset:end], part_timestamps
                ):
                    raise ValueError(
                        f"Original frame timestamps do not match the merged "
                        f"subject_003/session_01 map for {part}"
                    )
                specs.append({
                    "subject": subject,
                    "source_session": session,
                    "session": f"session_01_{part}",
                    "recording_id": f"{subject}_session_01_{part}",
                    "source_split": source_split,
                    "paths": paths,
                    "pose_slice": (offset, end),
                    "annotations": rows,
                    "ignored_annotations": ignored_grouped.get((subject, session), []),
                })
                offset = end
            if offset != len(canonical_timestamps):
                raise ValueError(
                    "Original subject_003 segments do not cover the merged "
                    "video frame map"
                )
            continue

        paths = session_paths(subject, session)
        specs.append({
            "subject": subject,
            "source_session": session,
            "session": session,
            "recording_id": f"{subject}_{session}",
            "source_split": source_split,
            "paths": paths,
            "pose_slice": None,
            "annotations": rows,
            "ignored_annotations": ignored_grouped.get((subject, session), []),
        })
    if not specs:
        raise ValueError(f"No CWV-HAR recordings found for split {split!r}")
    return specs, expected_annotation_keys


def _map_intervals(
    rows: list[dict[str, str]],
    start_ms: int,
    end_ms: int,
    duration: float,
    *,
    include_class: bool,
) -> tuple[list[dict[str, str]], set[tuple[str, str, str]]]:
    mapped = []
    keys = set()
    for row in rows:
        row_start = int(row["start_utc_ms"])
        row_end = int(row["end_utc_ms"])
        if row_start >= end_ms or row_end <= start_ms:
            continue
        start = max(0.0, (row_start - start_ms) / 1000.0)
        end = min(duration, (row_end - start_ms) / 1000.0)
        if end <= start:
            raise ValueError(
                f"Annotation has no duration after mapping: "
                f"{row.get('subject_id')}/{row.get('session_id')}/"
                f"{row.get('instance_id')}"
            )
        if include_class:
            key = (row["subject_id"], row["session_id"], row["instance_id"])
            keys.add(key)
            mapped.append({
                "start_sec": f"{start:.6f}",
                "end_sec": f"{end:.6f}",
                "label": row["class_name"],
                "class_id": str(int(row["class_id"])),
            })
        else:
            mapped.append({
                "start_sec": f"{start:.6f}",
                "end_sec": f"{end:.6f}",
            })
    return mapped, keys


def prepare(
    split: str = "val",
    output_root: Path = OUTPUT_ROOT,
    session_ids: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    annotations = read_csv_rows(DATASET_ROOT / "annotations_valid.csv")
    ignored_annotations = read_csv_rows(DATASET_ROOT / "annotations_invalid.csv")
    specs, expected_annotation_keys = _recording_specs(
        annotations, ignored_annotations, split
    )
    if session_ids is not None:
        missing = session_ids - {spec["recording_id"] for spec in specs}
        if missing:
            raise FileNotFoundError(f"Unknown CWV continuous session IDs: {sorted(missing)}")
        specs = [spec for spec in specs if spec["recording_id"] in session_ids]
        expected_annotation_keys = {
            (spec["subject"], spec["source_session"], row["instance_id"])
            for spec in specs
            for row in spec["annotations"]
        }

    processor = SkeletonProcessor()
    prepared = 0
    assigned_annotation_keys = set()
    split_counts: dict[str, int] = defaultdict(int)
    for spec in specs:
        subject = spec["subject"]
        session = spec["session"]
        paths = spec["paths"]
        for name, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing CWV {name} input: {path}")

        frame_ids, video_timestamps = read_frame_map(paths["video_frames"])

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

        _, pose_timestamps = read_frame_map(paths["pose_frames"])
        if spec["pose_slice"] is None:
            pose_slice = (0, total_frames)
        else:
            pose_slice = spec["pose_slice"]
        pose_start, pose_end = pose_slice
        if not np.array_equal(
            video_timestamps, pose_timestamps[pose_start:pose_end]
        ):
            raise ValueError(f"Pose/video timestamps differ for {subject}/{session}")
        raw_pose = processor.load_pose_json(paths["pose"])
        full_skeleton = (
            processor.normalize(raw_pose) if raw_pose is not None else None
        )
        if full_skeleton is None or pose_end > len(full_skeleton):
            raise ValueError(f"Cannot normalize full-session pose for {subject}/{session}")
        skeleton = full_skeleton[pose_start:pose_end]
        if len(skeleton) != total_frames:
            raise ValueError(f"Pose/video frame count mismatch for {subject}/{session}")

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
        video_end_ms = video_start_ms + int(round(duration * 1000.0))
        valid_rows, annotation_keys = _map_intervals(
            spec["annotations"],
            video_start_ms,
            video_end_ms,
            duration,
            include_class=True,
        )
        ignored_rows, _ = _map_intervals(
            spec["ignored_annotations"],
            video_start_ms,
            video_end_ms,
            duration,
            include_class=False,
        )
        duplicate_keys = assigned_annotation_keys & annotation_keys
        if duplicate_keys:
            raise ValueError(
                f"Valid annotations mapped to multiple recordings: "
                f"{sorted(duplicate_keys)}"
            )
        assigned_annotation_keys.update(annotation_keys)
        if not valid_rows:
            raise ValueError(f"No valid actions mapped to {spec['recording_id']}")

        output_dir = output_root / spec["recording_id"]
        required = (
            output_dir / "video.mp4",
            output_dir / "skeleton.npy",
            output_dir / "imu.npy",
            output_dir / "imu_valid_mask.npy",
            output_dir / "annotation.csv",
            output_dir / "ignored_annotation.csv",
            output_dir / "metadata.json",
        )
        if all(path.exists() for path in required):
            print(f"Already prepared: {spec['recording_id']}")
            split_counts[spec["source_split"]] += 1
            continue
        legacy_required = tuple(
            path for path in required if path.name != "ignored_annotation.csv"
        )
        if (
            not (output_dir / "ignored_annotation.csv").exists()
            and all(path.exists() for path in legacy_required)
        ):
            print(f"Already prepared (legacy): {spec['recording_id']}")
            split_counts[spec["source_split"]] += 1
            continue
        if any(path.exists() for path in required):
            raise FileExistsError(
                f"Partial continuous output exists for {spec['recording_id']}: "
                f"{output_dir}"
            )

        if dry_run:
            print(
                f"Validated {spec['recording_id']}: split={spec['source_split']}, "
                f"{len(valid_rows)} actions, {len(ignored_rows)} ignored intervals, "
                f"{total_frames} frames, {len(imu)} IMU samples"
            )
            split_counts[spec["source_split"]] += 1
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        _ensure_video_link(paths["video"], output_dir / "video.mp4")
        np.save(output_dir / "skeleton.npy", skeleton.astype(np.float32))
        np.save(output_dir / "imu.npy", imu)
        np.save(output_dir / "imu_valid_mask.npy", imu_valid_mask)
        write_annotations(output_dir / "annotation.csv", valid_rows)
        write_ignored_annotations(
            output_dir / "ignored_annotation.csv", ignored_rows
        )
        metadata = {
            "source_dataset": "CWV-HAR",
            "source_video": str(paths["video"].resolve()),
            "subject": subject,
            "scene": "default",
            "session": session,
            "recording_id": spec["recording_id"],
            "source_session": spec["source_session"],
            "source_split": spec["source_split"],
            "duration_sec": duration,
            "fps": fps,
            "num_frames": total_frames,
            "imu_valid_mask_file": "imu_valid_mask.npy",
            "skeleton_format": "normalized_coco17_xy_confidence",
            "num_annotation_segments": len(valid_rows),
            "num_ignored_annotation_segments": len(ignored_rows),
            "imu_format": "raw_xyz",
            "imu_stats": imu_stats,
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        prepared += 1
        split_counts[spec["source_split"]] += 1
        print(
            f"Prepared {spec['recording_id']}: {len(valid_rows)} annotations, "
            f"{total_frames} frames, {len(imu)} IMU samples"
        )

    if session_ids is None and assigned_annotation_keys != expected_annotation_keys:
        missing = expected_annotation_keys - assigned_annotation_keys
        extra = assigned_annotation_keys - expected_annotation_keys
        raise ValueError(
            f"CWV annotation mapping mismatch; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )
    summary = {
        "recordings": dict(split_counts),
        "newly_prepared": prepared,
        "valid_annotations": len(assigned_annotation_keys),
        "output_root": str(output_root.resolve()),
    }
    if not dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "preparation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("train", "val", "all"), default="val"
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--session-ids", nargs="+", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    prepare(
        split=args.split,
        output_root=args.output_root,
        session_ids=set(args.session_ids) if args.session_ids else None,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
