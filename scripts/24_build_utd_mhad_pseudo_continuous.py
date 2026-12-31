#!/usr/bin/env python3
"""Build virtual pseudo-continuous streams from UTD-MHAD validation clips."""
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
DEFAULT_OUTPUT = ROOT / "data/UTD-MHAD/pseudo_untrimmed/x_subject"
MODALITIES = ("rgb", "skeleton", "imu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/UTD-MHAD")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="val",
        help="Build validation, train, or both pseudo-continuous splits",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        default=ROOT / "configs/utd_mhad/classes.yaml",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imu-hz", type=float, default=50.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing manifest: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_source(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def load_class_names(path: Path) -> list[str]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = config["classes"]
    count = int(config["num_classes"])
    return [str(classes.get(index, classes.get(str(index)))) for index in range(count)]


def load_split_manifests(
    root: Path, split: str
) -> dict[str, dict[str, dict[str, str]]]:
    manifest_root = root / "derived" / "manifests" / "x_subject"
    manifests = {}
    for modality in MODALITIES:
        rows = read_csv(manifest_root / modality / f"{split}.csv")
        indexed = {row["clip_id"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{modality} validation manifest has duplicate clip IDs")
        manifests[modality] = indexed
    rgb_ids = set(manifests["rgb"])
    if not rgb_ids or any(set(manifests[modality]) != rgb_ids for modality in MODALITIES):
        raise ValueError("UTD-MHAD validation modality manifests have different clip IDs")
    for clip_id in sorted(rgb_ids):
        rgb_row = manifests["rgb"][clip_id]
        for modality in ("skeleton", "imu"):
            row = manifests[modality][clip_id]
            for field in ("class_id", "subject", "session"):
                if row[field] != rgb_row[field]:
                    raise ValueError(
                        f"{clip_id}: RGB and {modality} disagree on {field}"
                    )
    return manifests


def resample_time_series(values: np.ndarray, target_len: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim < 2 or not len(values) or target_len < 1:
        raise ValueError(
            f"Cannot resample shape {values.shape} to {target_len} time steps"
        )
    if len(values) == target_len:
        return np.ascontiguousarray(values)
    flattened = values.reshape(len(values), -1)
    old_axis = np.linspace(0.0, 1.0, num=len(values), dtype=np.float64)
    new_axis = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
    result = np.stack(
        [np.interp(new_axis, old_axis, flattened[:, index])
         for index in range(flattened.shape[1])],
        axis=1,
    )
    return np.ascontiguousarray(
        result.reshape((target_len, *values.shape[1:])), dtype=np.float32
    )


def deterministic_order(
    rows: list[dict[str, str]], group: tuple[str, str], seed: int
) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: row["clip_id"])
    token = f"{seed}|{'|'.join(group)}".encode("utf-8")
    group_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    random.Random(group_seed).shuffle(ordered)
    return ordered


def video_properties(path: Path) -> tuple[float, int]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open UTD-MHAD video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if fps <= 0 or frames <= 0:
        raise ValueError(f"Invalid UTD-MHAD video metadata for {path}")
    return fps, frames


def build_sequence(
    group: tuple[str, str],
    rows: list[dict[str, str]],
    manifests: dict[str, dict[str, dict[str, str]]],
    output_root: Path,
    class_names: list[str],
    seed: int,
    imu_hz: float,
    split: str,
    dry_run: bool,
    force: bool,
) -> dict:
    subject, trial = group
    sequence_id = f"{subject}_{trial}"
    target_dir = output_root / split / sequence_id
    ordered_rows = deterministic_order(rows, group, seed)

    prepared = []
    fps = None
    total_frames = 0
    total_imu_samples = 0
    for rgb_row in ordered_rows:
        clip_id = rgb_row["clip_id"]
        video_path = resolve_source(rgb_row["rgb_path"])
        skeleton_path = resolve_source(manifests["skeleton"][clip_id]["skeleton_path"])
        imu_path = resolve_source(manifests["imu"][clip_id]["imu_path"])
        if not video_path.is_file() or not skeleton_path.is_file() or not imu_path.is_file():
            raise FileNotFoundError(f"{clip_id}: missing RGB, skeleton, or IMU data")

        source_fps, frame_count = video_properties(video_path)
        if fps is None:
            fps = source_fps
        elif abs(source_fps - fps) > 0.1:
            raise ValueError(
                f"{clip_id}: FPS {source_fps:g} differs from stream FPS {fps:g}"
            )

        skeleton = np.load(skeleton_path, allow_pickle=False)
        if skeleton.ndim != 3 or skeleton.shape[1:] != (20, 3):
            raise ValueError(f"{clip_id}: expected normalized UTD skeleton (T,20,3), got {skeleton.shape}")
        if not np.isfinite(skeleton).all():
            raise ValueError(f"{clip_id}: non-finite skeleton coordinates")
        skeleton = resample_time_series(skeleton, frame_count)

        imu = np.load(imu_path, allow_pickle=False)
        if imu.ndim != 2 or imu.shape[1] != 6 or not np.isfinite(imu).all():
            raise ValueError(f"{clip_id}: expected finite six-axis IMU (T,6), got {imu.shape}")
        imu_start = round(total_frames / fps * imu_hz)
        imu_end = round((total_frames + frame_count) / fps * imu_hz)
        imu = resample_time_series(imu, imu_end - imu_start)

        class_id = int(rgb_row["class_id"])
        if not 0 <= class_id < len(class_names):
            raise ValueError(f"{clip_id}: invalid class_id {class_id}")
        if rgb_row["action"] != class_names[class_id]:
            raise ValueError(
                f"{clip_id}: action {rgb_row['action']!r} does not match "
                f"class {class_names[class_id]!r}"
            )

        prepared.append({
            "clip_id": clip_id,
            "video_path": video_path,
            "class_id": class_id,
            "label": class_names[class_id],
            "frame_start": total_frames,
            "frame_end": total_frames + frame_count,
            "imu_start": imu_start,
            "imu_end": imu_end,
            "skeleton": skeleton,
            "imu": imu,
            "source_num_frames": frame_count,
        })
        total_frames += frame_count
        total_imu_samples = imu_end

    if not prepared or fps is None:
        raise ValueError(f"{sequence_id}: no complete validation clips")

    result = {
        "sequence_id": sequence_id,
        "subject": subject,
        "trial": trial,
        "split": split,
        "num_events": len(prepared),
        "num_frames": total_frames,
        "num_imu_samples": total_imu_samples,
        "duration_sec": total_frames / fps,
        "fps": fps,
        "status": "dry-run" if dry_run else "created",
    }
    if dry_run:
        return result

    if target_dir.exists():
        if not force:
            raise FileExistsError(
                f"Pseudo-continuous output exists: {target_dir}; use --force to rebuild"
            )
        shutil.rmtree(target_dir)

    parent = target_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{sequence_id}.", dir=parent))
    try:
        skeleton_full = np.concatenate(
            [clip["skeleton"] for clip in prepared], axis=0
        )
        imu_full = np.concatenate([clip["imu"] for clip in prepared], axis=0)
        if len(skeleton_full) != total_frames or len(imu_full) != total_imu_samples:
            raise RuntimeError(f"{sequence_id}: concatenated modality lengths disagree")
        np.save(temp_dir / "skeleton.npy", skeleton_full, allow_pickle=False)
        np.save(temp_dir / "imu.npy", imu_full, allow_pickle=False)

        segment_rows = []
        annotations = []
        for clip in prepared:
            start = clip["frame_start"]
            end = clip["frame_end"]
            segment_rows.append({
                "start_frame": start,
                "end_frame": end,
                "source_num_frames": clip["source_num_frames"],
                "source_rgb_path": str(clip["video_path"]),
                "clip_id": clip["clip_id"],
                "class_id": clip["class_id"],
                "label": clip["label"],
                "imu_start_sample": clip["imu_start"],
                "imu_end_sample": clip["imu_end"],
            })
            annotations.append({
                "start_sec": f"{start / fps:.6f}",
                "end_sec": f"{end / fps:.6f}",
                "label": clip["label"],
                "class_id": clip["class_id"],
            })
        write_csv(
            temp_dir / "segments.csv",
            (
                "start_frame", "end_frame", "source_num_frames",
                "source_rgb_path", "clip_id", "class_id", "label",
                "imu_start_sample", "imu_end_sample",
            ),
            segment_rows,
        )
        write_csv(
            temp_dir / "annotation.csv",
            ("start_sec", "end_sec", "label", "class_id"),
            annotations,
        )
        metadata = {
            "dataset_kind": "pseudo_untrimmed_from_trimmed_clips",
            "protocol": "x_subject",
            "split": split,
            "sequence_id": sequence_id,
            "recording_id": sequence_id,
            "subject": subject,
            "scene": "utd_mhad",
            "session": trial,
            "trial_id": trial,
            "fps": fps,
            "imu_hz": imu_hz,
            "imu_stats": {"sampling_rate_hz": imu_hz},
            "num_frames": total_frames,
            "num_imu_samples": total_imu_samples,
            "duration_sec": total_frames / fps,
            "skeleton_format": "normalized_utd_mhad_20_joint_xyz",
            "video_source_type": "virtual_timeline_from_segments_csv",
            "has_background": False,
            "order_seed": seed,
            "num_events": len(prepared),
        }
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temp_dir, target_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    result["directory"] = str(target_dir)
    return result


def main() -> int:
    args = parse_args()
    if args.imu_hz <= 0:
        raise ValueError("--imu-hz must be positive")
    root = args.root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    class_names = load_class_names(args.classes.expanduser().resolve())
    splits = ("train", "val") if args.split == "all" else (args.split,)
    all_results: list[dict] = []
    manifests_by_split = {}
    for split in splits:
        manifests = load_split_manifests(root, split)
        manifests_by_split[split] = manifests
        groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for row in manifests["rgb"].values():
            groups[(row["subject"], row["session"])].append(row)
        all_results.extend(
            build_sequence(
                group=group,
                rows=rows,
                manifests=manifests,
                output_root=output_root,
                class_names=class_names,
                seed=args.seed,
                imu_hz=args.imu_hz,
                split=split,
                dry_run=args.dry_run,
                force=args.force,
            )
            for group, rows in sorted(groups.items())
        )

    summary = {
        "protocol": "x_subject",
        "split": args.split,
        "num_clips": sum(len(data["rgb"]) for data in manifests_by_split.values()),
        "num_sequences": len(all_results),
        "num_frames": sum(int(row["num_frames"]) for row in all_results),
        "num_events": sum(int(row["num_events"]) for row in all_results),
        "has_background": False,
        "sequences": all_results,
    }
    if not args.dry_run:
        output_root.mkdir(parents=True, exist_ok=True)
        temp_manifest = output_root / ".manifest.csv.tmp"
        write_csv(
            temp_manifest,
            (
                "sequence_id", "subject", "trial", "split", "num_events",
                "num_frames", "num_imu_samples", "duration_sec", "fps",
                "directory", "status",
            ),
            all_results,
        )
        os.replace(temp_manifest, output_root / "manifest.csv")
        (output_root / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
