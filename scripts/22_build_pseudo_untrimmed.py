#!/usr/bin/env python3
"""Build reproducible pseudo-untrimmed MMAct streams from trimmed clips."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "x_session_scene"
GROUP_FIELDS = ("subject", "scene", "session")
EVENT_FIELDS = ("subject", "scene", "session", "action")
STREAM_FIELDS = (*GROUP_FIELDS, "cam")
MANIFEST_ROOT = ROOT / "data/processed/MMAct/manifests/protocols" / PROTOCOL
DEFAULT_OUTPUT = ROOT / "data/processed/MMAct/pseudo_untrimmed" / PROTOCOL


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--classes", type=Path, default=ROOT / "configs/classes_mmact.yaml")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=("val",))
    parser.add_argument("--cameras", nargs="+", default=("cam1", "cam2", "cam3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imu-hz", type=float, default=50.0)
    parser.add_argument(
        "--max-imu-duration-diff-sec",
        type=float,
        default=0.1,
        help="Exclude clip events whose video and IMU durations differ more than this",
    )
    parser.add_argument("--limit-sequences", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def event_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in EVENT_FIELDS)


def group_key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in GROUP_FIELDS)


def stream_key(row: dict[str, str]) -> tuple[str, ...]:
    return (*group_key(row), str(row["cam"]))


def resolve_source(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_class_names(path: Path) -> list[str]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = config["classes"]
    count = int(config["num_classes"])
    return [str(classes.get(index, classes.get(str(index)))) for index in range(count)]


def load_protocol_manifests() -> dict[str, dict[str, list[dict[str, str]]]]:
    loaded: dict[str, dict[str, list[dict[str, str]]]] = {}
    for split in ("train", "val"):
        loaded[split] = {
            modality: read_csv(MANIFEST_ROOT / modality / f"{split}.csv")
            for modality in ("rgb", "skeleton", "imu")
        }
    return loaded


def validate_protocol(
    manifests: dict[str, dict[str, list[dict[str, str]]]],
) -> dict[str, dict[tuple[str, ...], dict[str, str]]]:
    train_groups = {group_key(row) for row in manifests["train"]["rgb"]}
    val_groups = {group_key(row) for row in manifests["val"]["rgb"]}
    if train_groups & val_groups:
        raise ValueError("x_session_scene train/val have overlapping subject-scene-session groups")

    train_events = {event_key(row) for row in manifests["train"]["rgb"]}
    val_events = {event_key(row) for row in manifests["val"]["rgb"]}
    if train_events & val_events:
        raise ValueError("x_session_scene train/val have overlapping physical events")

    imu_by_split: dict[str, dict[tuple[str, ...], dict[str, str]]] = {}
    for split, data in manifests.items():
        rgb_by_id = {row["clip_id"]: row for row in data["rgb"]}
        skeleton_by_id = {row["clip_id"]: row for row in data["skeleton"]}
        if len(rgb_by_id) != len(data["rgb"]) or len(skeleton_by_id) != len(data["skeleton"]):
            raise ValueError(f"{split}: duplicate clip_id in RGB or skeleton manifest")
        if rgb_by_id.keys() != skeleton_by_id.keys():
            raise ValueError(f"{split}: RGB and skeleton clip_id sets differ")
        event_camera_pairs = [
            (*event_key(row), str(row["cam"])) for row in data["rgb"]
        ]
        if len(event_camera_pairs) != len(set(event_camera_pairs)):
            raise ValueError(f"{split}: duplicate physical event/view rows")

        for clip_id, rgb_row in rgb_by_id.items():
            skeleton_row = skeleton_by_id[clip_id]
            for field in (*EVENT_FIELDS, "cam", "class_id"):
                if str(rgb_row[field]) != str(skeleton_row[field]):
                    raise ValueError(f"{split}/{clip_id}: RGB and skeleton disagree on {field}")

        event_index: dict[tuple[str, ...], dict[str, str]] = {}
        for row in data["imu"]:
            key = event_key(row)
            if key in event_index:
                raise ValueError(f"{split}: duplicate IMU physical event {key}")
            event_index[key] = row
        for row in data["rgb"]:
            imu_row = event_index.get(event_key(row))
            if imu_row and str(imu_row["class_id"]) != str(row["class_id"]):
                raise ValueError(
                    f"{split}/{row['clip_id']}: RGB and IMU disagree on class_id"
                )
        imu_by_split[split] = event_index
    return imu_by_split


def resample_imu(
    values: np.ndarray,
    target_samples: int,
    imu_hz: float,
    max_duration_diff_sec: float,
) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 2:
        raise ValueError(f"Expected IMU shape (T, 3) with T >= 2, got {values.shape}")
    if target_samples < 2:
        raise ValueError(f"Invalid target IMU sample count: {target_samples}")
    if len(values) == target_samples:
        return values.astype(np.float32, copy=False)
    allowed_samples = max(2, int(np.ceil(max_duration_diff_sec * imu_hz)))
    if abs(len(values) - target_samples) > allowed_samples:
        raise ValueError(
            f"IMU/video duration mismatch: {len(values)} samples vs "
            f"{target_samples} expected"
        )
    old_axis = np.linspace(0.0, 1.0, num=len(values), dtype=np.float64)
    new_axis = np.linspace(0.0, 1.0, num=target_samples, dtype=np.float64)
    return np.stack(
        [np.interp(new_axis, old_axis, values[:, axis]) for axis in range(3)],
        axis=1,
    ).astype(np.float32)


def deterministic_order(
    rows: list[dict[str, str]], key: tuple[str, ...], seed: int
) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: event_key(row))
    token = f"{seed}|{'|'.join(key)}".encode("utf-8")
    group_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    random.Random(group_seed).shuffle(ordered)
    return ordered


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def video_properties(path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {path}")
    props = (
        float(capture.get(cv2.CAP_PROP_FPS)),
        int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    capture.release()
    if props[0] <= 0 or props[1] <= 0 or props[2] <= 0 or props[3] <= 0:
        raise ValueError(f"Invalid video properties for {path}: {props}")
    return props


def verify_sequence(sequence_dir: Path) -> dict[str, bool | int | str | None]:
    metadata = json.loads((sequence_dir / "metadata.json").read_text(encoding="utf-8"))
    expected_frames = int(metadata["num_frames"])
    expected_fps = float(metadata["fps"])
    expected_imu_hz = float(metadata["imu_hz"])
    checks: dict[str, bool | int | str | None] = {}

    skeleton = np.load(sequence_dir / "skeleton.npy", mmap_mode="r", allow_pickle=False)
    imu = np.load(sequence_dir / "imu.npy", mmap_mode="r", allow_pickle=False)
    checks["skeleton_shape_ok"] = skeleton.shape == (expected_frames, 17, 3)
    checks["imu_shape_ok"] = imu.ndim == 2 and imu.shape[1] == 3

    expected_imu_samples = int(metadata["num_imu_samples"])
    checks["imu_length_ok"] = len(imu) == expected_imu_samples
    with (sequence_dir / "segments.csv").open(newline="", encoding="utf-8") as stream:
        segments = list(csv.DictReader(stream))
    with (sequence_dir / "annotation.csv").open(newline="", encoding="utf-8") as stream:
        annotations = list(csv.DictReader(stream))
    video_path = sequence_dir / "video.mp4"
    materialized_video = video_path.is_file()
    output_capture = cv2.VideoCapture(str(video_path)) if materialized_video else None
    if output_capture is not None and not output_capture.isOpened():
        raise RuntimeError(f"Cannot reopen generated video: {video_path}")
    reported_frames = (
        int(output_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if output_capture is not None else expected_frames
    )
    reported_fps = (
        float(output_capture.get(cv2.CAP_PROP_FPS))
        if output_capture is not None else expected_fps
    )

    cursor = 0
    total_source_frames = 0
    skeleton_exact = True
    imu_exact = True
    annotation_exact = len(annotations) == len(segments)
    boundary_samples_ok = True
    source_fps_ok = True
    boundary_samples_decoded = 0
    for index, segment in enumerate(segments):
        start = int(segment["start_frame"])
        end = int(segment["end_frame"])
        if start != cursor or end <= start:
            raise ValueError(f"{sequence_dir}: non-contiguous segment frame ranges")
        source_frames = int(segment["source_num_frames"])
        if end - start != source_frames:
            raise ValueError(f"{sequence_dir}: segment frame count does not match source")
        if index < len(annotations):
            annotation = annotations[index]
            if (
                annotation["label"] != segment["label"]
                or int(annotation["class_id"]) != int(segment["class_id"])
                or abs(float(annotation["start_sec"]) - float(segment["start_sec"])) > 1e-6
                or abs(float(annotation["end_sec"]) - float(segment["end_sec"])) > 1e-6
            ):
                annotation_exact = False

        source_skeleton = np.load(
            resolve_source(segment["source_skeleton_path"]),
            mmap_mode="r",
            allow_pickle=False,
        )
        output_skeleton = skeleton[start:end]
        if source_skeleton.shape != output_skeleton.shape or not np.array_equal(
            source_skeleton, output_skeleton, equal_nan=True
        ):
            skeleton_exact = False

        imu_start = int(segment["imu_start_sample"])
        imu_end = int(segment["imu_end_sample"])
        source_imu = np.load(
            resolve_source(segment["source_imu_path"]),
            mmap_mode="r",
            allow_pickle=False,
        )
        target_samples = imu_end - imu_start
        expected_imu = resample_imu(
            source_imu,
            target_samples,
            expected_imu_hz,
            float(metadata["max_imu_duration_diff_sec"]),
        )
        if not np.array_equal(expected_imu, imu[imu_start:imu_end], equal_nan=True):
            imu_exact = False

        source_video = cv2.VideoCapture(resolve_source(segment["source_rgb_path"]).as_posix())
        if not source_video.isOpened():
            raise RuntimeError(f"Cannot reopen source video for reverse check: {segment['source_rgb_path']}")
        source_reported_frames = int(source_video.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = float(source_video.get(cv2.CAP_PROP_FPS))
        if source_reported_frames != source_frames:
            source_fps_ok = False
        if abs(source_fps - expected_fps) > 0.1:
            source_fps_ok = False
        for source_index, output_index in (
            (0, start),
            (source_frames - 1, end - 1),
        ):
            source_video.set(cv2.CAP_PROP_POS_FRAMES, source_index)
            source_ok, source_frame = source_video.read()
            if not source_ok:
                boundary_samples_ok = False
                continue
            boundary_samples_decoded += 1
            if output_capture is not None:
                output_capture.set(cv2.CAP_PROP_POS_FRAMES, output_index)
                output_ok, output_frame = output_capture.read()
                if not output_ok:
                    boundary_samples_ok = False
                else:
                    if source_frame.shape != output_frame.shape:
                        source_frame = cv2.resize(
                            source_frame,
                            (output_frame.shape[1], output_frame.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                    mean_error = float(cv2.absdiff(source_frame, output_frame).mean())
                    if mean_error > 35.0:
                        boundary_samples_ok = False
        source_video.release()
        cursor = end
        total_source_frames += source_frames
    if output_capture is not None:
        decoded_frames = 0
        output_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, _ = output_capture.read()
            if not ok:
                break
            decoded_frames += 1
        output_capture.release()
    else:
        decoded_frames = None

    checks["video_reported_frames"] = reported_frames
    checks["video_decoded_frames"] = decoded_frames
    checks["video_decode_scope"] = (
        "all_output_frames" if materialized_video else "source_clip_boundaries_only"
    )
    checks["video_boundary_samples_decoded"] = boundary_samples_decoded
    checks["video_frame_count_ok"] = (
        reported_frames == expected_frames
        and (decoded_frames == expected_frames if materialized_video else True)
        and total_source_frames == expected_frames
    )
    checks["video_fps_ok"] = (
        abs(reported_fps - expected_fps) <= 0.1 and source_fps_ok
    )
    checks["segments_cover_video"] = cursor == expected_frames
    checks["skeleton_round_trip_ok"] = skeleton_exact
    checks["imu_round_trip_ok"] = imu_exact
    checks["annotation_count_ok"] = annotation_exact
    checks["video_boundary_samples_ok"] = boundary_samples_ok
    checks["segment_count"] = len(segments)
    checks["all_passed"] = all(
        value for key, value in checks.items()
        if key.endswith("_ok") or key == "segments_cover_video"
    )
    (sequence_dir / "verification.json").write_text(
        json.dumps(checks, indent=2) + "\n", encoding="utf-8"
    )
    if not checks["all_passed"]:
        raise RuntimeError(f"Reverse verification failed for {sequence_dir}: {checks}")
    return checks


def build_sequence(
    split: str,
    key: tuple[str, ...],
    rows: list[dict[str, str]],
    skeleton_by_id: dict[str, dict[str, str]],
    imu_by_event: dict[tuple[str, ...], dict[str, str]],
    video_info_by_id: dict[str, tuple[float, int, int, int]],
    output_root: Path,
    class_names: list[str],
    seed: int,
    imu_hz: float,
    max_imu_duration_diff_sec: float,
) -> dict[str, str | int | float]:
    sequence_id = "_".join(key)
    target_dir = output_root / split / sequence_id
    if target_dir.exists():
        verify_sequence(target_dir)
        metadata = json.loads((target_dir / "metadata.json").read_text(encoding="utf-8"))
        return {
            "split": split,
            "sequence_id": sequence_id,
            "directory": str(target_dir.relative_to(output_root)),
            "subject": key[0],
            "scene": key[1],
            "session": key[2],
            "cam": key[3],
            "num_frames": int(metadata["num_frames"]),
            "num_events": len(metadata["segments"]),
            "status": "verified-existing",
        }

    sequence_dir = target_dir.parent
    sequence_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{sequence_id}.", dir=sequence_dir))
    try:
        ordered_rows = deterministic_order(rows, key, seed)
        prepared: list[dict] = []
        output_fps: float | None = None
        total_frames = 0
        total_imu_samples = 0

        for row in ordered_rows:
            rgb_path = resolve_source(row["rgb_path"])
            skeleton_row = skeleton_by_id[row["clip_id"]]
            event = event_key(row)
            imu_row = imu_by_event[event]
            skeleton_path = resolve_source(skeleton_row["skeleton_path"])
            imu_path = resolve_source(imu_row["imu_path"])
            if not rgb_path.is_file() or not skeleton_path.is_file() or not imu_path.is_file():
                raise FileNotFoundError(
                    f"{row['clip_id']}: missing RGB/skeleton/IMU source"
                )

            source_fps, source_frames, _, _ = video_info_by_id[row["clip_id"]]
            if source_frames != int(row["num_frames"]):
                raise ValueError(
                    f"{row['clip_id']}: manifest has {row['num_frames']} frames, "
                    f"video reports {source_frames}"
                )
            if output_fps is None:
                output_fps = source_fps
            elif abs(source_fps - output_fps) > 0.1:
                raise ValueError(
                    f"{row['clip_id']}: FPS {source_fps:.3f} differs from "
                    f"sequence FPS {output_fps:.3f}"
                )

            skeleton = np.load(skeleton_path, allow_pickle=False)
            if skeleton.shape != (source_frames, 17, 3):
                raise ValueError(
                    f"{row['clip_id']}: expected skeleton "
                    f"({source_frames},17,3), got {skeleton.shape}"
                )
            imu_source = np.load(imu_path, allow_pickle=False)
            target_samples = round(source_frames / output_fps * imu_hz)
            imu = resample_imu(
                imu_source, target_samples, imu_hz, max_imu_duration_diff_sec
            )
            class_id = int(row["class_id"])
            if not 0 <= class_id < len(class_names):
                raise ValueError(f"{row['clip_id']}: invalid class_id {class_id}")
            if row["action"].casefold() != class_names[class_id].casefold():
                raise ValueError(
                    f"{row['clip_id']}: action {row['action']!r} does not match "
                    f"class {class_names[class_id]!r}"
                )
            prepared.append({
                "row": row,
                "rgb_path": rgb_path,
                "skeleton_path": skeleton_path,
                "imu_path": imu_path,
                "skeleton": skeleton,
                "imu": imu,
                "source_fps": source_fps,
                "frames": source_frames,
                "class_id": class_id,
                "frame_start": total_frames,
                "frame_end": total_frames + source_frames,
                "imu_start": total_imu_samples,
                "imu_end": total_imu_samples + target_samples,
                "imu_duration_diff_sec": abs(
                    len(imu_source) / imu_hz - source_frames / source_fps
                ),
            })
            total_frames += source_frames
            total_imu_samples += target_samples

        if not prepared or output_fps is None:
            raise ValueError(f"{sequence_id}: no complete multimodal events")

        skeleton_full = np.concatenate(
            [clip["skeleton"].astype(np.float32, copy=False) for clip in prepared],
            axis=0,
        )
        imu_full = np.concatenate([clip["imu"] for clip in prepared], axis=0)
        np.save(temp_dir / "skeleton.npy", skeleton_full)
        np.save(temp_dir / "imu.npy", imu_full)

        segment_rows: list[dict] = []
        annotation_rows: list[dict] = []
        metadata_segments: list[dict] = []
        for clip in prepared:
            row = clip["row"]
            segment = {
                "start_frame": clip["frame_start"],
                "end_frame": clip["frame_end"],
                "start_sec": f"{clip['frame_start'] / output_fps:.6f}",
                "end_sec": f"{clip['frame_end'] / output_fps:.6f}",
                "clip_id": row["clip_id"],
                "subject": row["subject"],
                "scene": row["scene"],
                "session": row["session"],
                "cam": row["cam"],
                "action": row["action"],
                "label": class_names[clip["class_id"]],
                "class_id": clip["class_id"],
                "source_rgb_path": str(clip["rgb_path"].relative_to(ROOT)),
                "source_skeleton_path": str(clip["skeleton_path"].relative_to(ROOT)),
                "source_imu_path": str(clip["imu_path"].relative_to(ROOT)),
                "source_num_frames": clip["frames"],
                "imu_start_sample": clip["imu_start"],
                "imu_end_sample": clip["imu_end"],
                "imu_duration_diff_sec": f"{clip['imu_duration_diff_sec']:.6f}",
            }
            segment_rows.append(segment)
            annotation_rows.append({
                "start_sec": segment["start_sec"],
                "end_sec": segment["end_sec"],
                "label": segment["label"],
                "class_id": segment["class_id"],
            })
            metadata_segments.append({
                "clip_id": row["clip_id"],
                "action": row["action"],
                "class_id": clip["class_id"],
                "start_frame": clip["frame_start"],
                "end_frame": clip["frame_end"],
                "source_fps": clip["source_fps"],
            })
        write_csv(
            temp_dir / "segments.csv",
            (
                "start_frame", "end_frame", "start_sec", "end_sec", "clip_id",
                "subject", "scene", "session", "cam", "action", "label",
                "class_id", "source_skeleton_path", "source_imu_path",
                "source_rgb_path", "source_num_frames",
                "imu_start_sample", "imu_end_sample",
                "imu_duration_diff_sec",
            ),
            segment_rows,
        )
        write_csv(
            temp_dir / "annotation.csv",
            ("start_sec", "end_sec", "label", "class_id"),
            annotation_rows,
        )
        with (temp_dir / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame_idx", "time_sec"))
            writer.writerows(
                (index, f"{index / output_fps:.6f}")
                for index in range(total_frames)
            )
        metadata = {
            "dataset_kind": "pseudo_untrimmed_from_trimmed_clips",
            "protocol": PROTOCOL,
            "split": split,
            "sequence_id": sequence_id,
            "recording_id": sequence_id,
            "source_split": split,
            "subject": key[0],
            "scene": key[1],
            "session": key[2],
            "cam": key[3],
            "fps": output_fps,
            "imu_hz": imu_hz,
            "imu_stats": {"sampling_rate_hz": imu_hz},
            "max_imu_duration_diff_sec": max_imu_duration_diff_sec,
            "video_source_type": "virtual_timeline_from_segments_csv",
            "num_frames": total_frames,
            "num_imu_samples": total_imu_samples,
            "duration_sec": total_frames / output_fps,
            "skeleton_format": "per_clip_normalized_coco17_xy_confidence",
            "imu_format": "raw_xyz_resampled_per_clip_to_50hz",
            "order_seed": seed,
            "segments": metadata_segments,
        }
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        verify_sequence(temp_dir)
        os.replace(temp_dir, target_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    return {
        "split": split,
        "sequence_id": sequence_id,
        "directory": str(target_dir.relative_to(output_root)),
        "subject": key[0],
        "scene": key[1],
        "session": key[2],
        "cam": key[3],
        "num_frames": total_frames,
        "num_events": len(prepared),
        "status": "created-and-verified",
    }


def write_root_manifest(output_root: Path, rows: list[dict]) -> None:
    fields = (
        "split", "sequence_id", "directory", "subject", "scene", "session",
        "cam", "num_frames", "num_events", "status",
    )
    temp_path = output_root / ".manifest.csv.tmp"
    write_csv(temp_path, fields, rows)
    os.replace(temp_path, output_root / "manifest.csv")


def verify_only(output_root: Path) -> int:
    sequence_dirs = sorted(
        path.parent
        for split in ("train", "val")
        for path in (output_root / split).glob("*/metadata.json")
    )
    if not sequence_dirs:
        raise FileNotFoundError(f"No pseudo-untrimmed sequences under {output_root}")
    results = [verify_sequence(path) for path in sequence_dirs]
    summary = {
        "verified_sequences": len(results),
        "all_passed": all(bool(result["all_passed"]) for result in results),
    }
    (output_root / "verification_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


def main() -> int:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()
    if args.verify_only:
        return verify_only(output_root)
    if args.imu_hz <= 0:
        raise ValueError("--imu-hz must be positive")
    if args.max_imu_duration_diff_sec < 0:
        raise ValueError("--max-imu-duration-diff-sec cannot be negative")
    if args.limit_sequences is not None and args.limit_sequences <= 0:
        raise ValueError("--limit-sequences must be positive")

    manifests = load_protocol_manifests()
    imu_by_split = validate_protocol(manifests)
    class_names = load_class_names(args.classes)
    all_outputs: list[dict] = []
    selected_cameras = set(args.cameras or [])
    incomplete_counts: dict[str, int] = {}

    for split in args.splits:
        data = manifests[split]
        skeleton_by_id = {row["clip_id"]: row for row in data["skeleton"]}
        groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
        for row in data["rgb"]:
            if selected_cameras and row["cam"] not in selected_cameras:
                continue
            groups[stream_key(row)].append(row)
        imu_events = imu_by_split[split]
        group_keys = sorted(groups)
        if args.limit_sequences is not None:
            group_keys = group_keys[:args.limit_sequences]
        excluded_rows: list[dict[str, str | int | float]] = []
        usable_groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
        video_info_by_id: dict[str, tuple[float, int, int, int]] = {}
        for key in group_keys:
            usable_rows = []
            for row in groups[key]:
                event = event_key(row)
                imu_row = imu_events.get(event)
                if imu_row is None or not imu_row.get("imu_path"):
                    excluded_rows.append({
                        "split": split,
                        "clip_id": row["clip_id"],
                        "subject": key[0],
                        "scene": key[1],
                        "session": key[2],
                        "cam": key[3],
                        "action": row["action"],
                        "reason": "missing_imu_event",
                        "duration_diff_sec": "",
                    })
                    continue
                rgb_path = resolve_source(row["rgb_path"])
                if not rgb_path.is_file():
                    raise FileNotFoundError(f"Missing RGB source: {rgb_path}")
                info = video_properties(rgb_path)
                fps, frame_count, _, _ = info
                if frame_count != int(row["num_frames"]):
                    raise ValueError(
                        f"{row['clip_id']}: manifest has {row['num_frames']} frames, "
                        f"video reports {frame_count}"
                    )
                imu_path = resolve_source(imu_row["imu_path"])
                if not imu_path.is_file():
                    raise FileNotFoundError(f"Missing IMU source: {imu_path}")
                imu_length = len(np.load(imu_path, mmap_mode="r", allow_pickle=False))
                duration_diff = abs(imu_length / args.imu_hz - frame_count / fps)
                if duration_diff > args.max_imu_duration_diff_sec:
                    excluded_rows.append({
                        "split": split,
                        "clip_id": row["clip_id"],
                        "subject": key[0],
                        "scene": key[1],
                        "session": key[2],
                        "cam": key[3],
                        "action": row["action"],
                        "reason": "imu_video_duration_mismatch",
                        "duration_diff_sec": f"{duration_diff:.6f}",
                    })
                    continue
                video_info_by_id[row["clip_id"]] = info
                usable_rows.append(row)
            if usable_rows:
                usable_groups[key] = usable_rows
            else:
                excluded_rows.append({
                    "split": split,
                    "clip_id": "",
                    "subject": key[0],
                    "scene": key[1],
                    "session": key[2],
                    "cam": key[3],
                    "action": "",
                    "reason": "no_time_aligned_events_left",
                    "duration_diff_sec": "",
                })
        group_keys = sorted(usable_groups)
        total_frames = sum(
            int(row["num_frames"])
            for key in group_keys
            for row in usable_groups[key]
        )
        print(
            f"[{split}] usable_sequences={len(group_keys)} "
            f"excluded_events_or_groups={len(excluded_rows)} "
            f"clips={sum(len(usable_groups[key]) for key in group_keys)} "
            f"frames={total_frames}"
        )
        incomplete_counts[split] = len(excluded_rows)
        if args.dry_run:
            continue

        output_root.mkdir(parents=True, exist_ok=True)
        write_csv(
            output_root / f"excluded_events_{split}.csv",
            (
                "split", "clip_id", "subject", "scene", "session", "cam",
                "action", "reason", "duration_diff_sec",
            ),
            excluded_rows,
        )
        existing_rows = []
        manifest_path = output_root / "manifest.csv"
        if manifest_path.is_file():
            existing_rows = read_csv(manifest_path)
        existing_by_id = {
            (row["split"], row["sequence_id"]): row for row in existing_rows
        }
        for index, key in enumerate(group_keys, start=1):
            print(f"[{split}] {index}/{len(group_keys)} {'_'.join(key)}", flush=True)
            result = build_sequence(
                split=split,
                key=key,
                rows=usable_groups[key],
                skeleton_by_id=skeleton_by_id,
                imu_by_event=imu_by_split[split],
                video_info_by_id=video_info_by_id,
                output_root=output_root,
                class_names=class_names,
                seed=args.seed,
                imu_hz=args.imu_hz,
                max_imu_duration_diff_sec=args.max_imu_duration_diff_sec,
            )
            existing_by_id[(split, result["sequence_id"])] = result
            write_root_manifest(output_root, list(existing_by_id.values()))
            all_outputs.append(result)

    if args.dry_run:
        return 0
    summary = {
        "dataset_kind": "pseudo_untrimmed_from_trimmed_clips",
        "protocol": PROTOCOL,
        "splits_requested": list(args.splits),
        "group_fields": list(GROUP_FIELDS),
        "sequence_fields": list(STREAM_FIELDS),
        "seed": args.seed,
        "limited_run": args.limit_sequences is not None,
        "sequences_created_or_verified": len(all_outputs),
        "excluded_events_or_groups": incomplete_counts,
        "output_root": str(output_root),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
