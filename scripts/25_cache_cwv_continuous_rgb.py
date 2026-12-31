#!/usr/bin/env python3
"""Cache resized RGB frames per full CWV-HAR recording for continuous training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.rgb.dataset import resize_center_crop


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"rgb_path", "clip_id"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid RGB manifest columns in {path}")
        return list(reader), list(reader.fieldnames or ())


def _cache_name(video_path: Path, size: int) -> str:
    identity = str(video_path.resolve()).encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:12]
    return f"{video_path.stem}_{digest}_{size}.npy"


def _cache_video(video_path: Path, cache_path: Path, size: int) -> int:
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing continuous RGB video: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV cannot open CWV video: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise ValueError(f"Invalid frame count for {video_path}: {frame_count}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(
        f".{cache_path.name}.{os.getpid()}.tmp"
    )
    cached = None
    decoded = 0
    try:
        cached = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=np.uint8,
            shape=(frame_count, size, size, 3),
        )
        while decoded < frame_count:
            ok, frame_bgr = capture.read()
            if not ok:
                raise RuntimeError(
                    f"Could not decode frame {decoded} from {video_path}"
                )
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            cached[decoded] = resize_center_crop(frame_rgb, size=size)
            decoded += 1
        cached.flush()
        del cached
        cached = None
        temporary_path.replace(cache_path)
    except Exception:
        if cached is not None:
            del cached
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
    return frame_count


def _valid_cache(path: Path, frame_count: int, size: int) -> bool:
    if not path.is_file():
        return False
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    return (
        frames.shape == (frame_count, size, size, 3)
        and frames.dtype == np.uint8
    )


def _write_manifest(
    path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
    cache_paths: dict[str, str],
) -> None:
    output_fields = list(fieldnames)
    if "rgb_session_cache_path" not in output_fields:
        output_fields.append("rgb_session_cache_path")

    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=output_fields)
            writer.writeheader()
            for row in rows:
                row["rgb_session_cache_path"] = cache_paths[row["rgb_path"]]
                writer.writerow(row)
        temporary_path.replace(path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def prepare(
    manifest_dir: Path,
    cache_root: Path,
    size: int = 224,
    force: bool = False,
) -> dict[str, int]:
    if size <= 0:
        raise ValueError("RGB cache size must be positive")
    manifest_paths = [manifest_dir / "train.csv", manifest_dir / "val.csv"]
    manifests = {
        path: _read_manifest(path)
        for path in manifest_paths
    }
    video_cache: OrderedDict[str, tuple[Path, int]] = OrderedDict()
    cache_root = cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    for rows, _ in manifests.values():
        for row in rows:
            video_path = Path(row["rgb_path"]).resolve()
            key = str(video_path)
            if key in video_cache:
                continue

            capture = cv2.VideoCapture(key)
            if not capture.isOpened():
                raise RuntimeError(f"OpenCV cannot open CWV video: {video_path}")
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            if frame_count <= 0:
                raise ValueError(
                    f"Invalid frame count for {video_path}: {frame_count}"
                )
            output_path = cache_root / _cache_name(video_path, size)
            if force or not _valid_cache(output_path, frame_count, size):
                print(f"Caching {video_path} -> {output_path}", flush=True)
                _cache_video(video_path, output_path, size)
            else:
                print(f"Cache exists: {output_path}", flush=True)
            video_cache[key] = (output_path, frame_count)

    for manifest_path, (rows, fieldnames) in manifests.items():
        cache_paths = {
            row["rgb_path"]: str(
                video_cache[str(Path(row["rgb_path"]).resolve())][0]
            )
            for row in rows
        }
        _write_manifest(manifest_path, rows, fieldnames, cache_paths)

    total_frames = sum(frame_count for _, frame_count in video_cache.values())
    result = {
        "recordings": len(video_cache),
        "frames": total_frames,
        "cache_bytes": sum(path.stat().st_size for path, _ in video_cache.values()),
    }
    print(
        f"Continuous RGB cache ready: {result['recordings']} recordings, "
        f"{result['frames']} frames, {result['cache_bytes'] / 1024**3:.2f} GiB",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=ROOT / "data/CWV-HAR/continuous_manifests/x_session_untrimmed",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=ROOT / "data/CWV-HAR/rgb_cache/continuous_224",
    )
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate cached frames even when a valid cache exists",
    )
    args = parser.parse_args()
    prepare(args.manifest_dir, args.cache_root, args.size, args.force)


if __name__ == "__main__":
    main()
