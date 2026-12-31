"""Extract MediaPipe pose landmarks for the project's 20 FPS videos.

Writes both native 33-landmark MediaPipe poses and a COCO-17 projection.
Timestamp and duplicate-frame alignment are stored in a companion CSV.
"""
import argparse
import csv
import importlib.metadata
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np


FPS_EXPECTED = 20.0
FPS_TOLERANCE = 0.1
COCO_KEYPOINTS = (
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)
COCO_FROM_MEDIAPIPE = (
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
)
MEDIAPIPE_KEYPOINTS = (
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)
FRAME_CSV_FIELDS = (
    "frame_key", "frame_idx", "timestamp_utc_ms", "capture_utc_ms",
    "dup", "person_count",
)


def read_frame_map(path: Path) -> list[dict[str, int]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"frame_idx", "timestamp_utc_ms", "capture_utc_ms", "dup"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"{path} must have CSV columns: {', '.join(sorted(required))}"
            )
        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                frame = {
                    "frame_idx": int(row["frame_idx"]),
                    "timestamp_utc_ms": int(row["timestamp_utc_ms"]),
                    "capture_utc_ms": int(row["capture_utc_ms"]),
                    "dup": int(row["dup"]),
                }
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid frame/timestamp value at {path}:{line_number}"
                ) from exc
            if frame["dup"] not in (0, 1):
                raise ValueError(f"dup must be 0 or 1 at {path}:{line_number}")
            rows.append(frame)

    if not rows:
        raise ValueError(f"No frame records found in {path}")
    for expected_index, row in enumerate(rows):
        if row["frame_idx"] != expected_index:
            raise ValueError(
                f"Non-contiguous frame_idx in {path}: expected {expected_index}, "
                f"got {row['frame_idx']}"
            )
        if (
            expected_index
            and row["timestamp_utc_ms"] <= rows[expected_index - 1]["timestamp_utc_ms"]
        ):
            raise ValueError(f"Non-increasing video timestamps in {path}")
    return rows


def check_video(
    video_path: Path,
    frame_rows: list[dict[str, int]],
    allow_non_20_fps: bool = False,
) -> tuple[cv2.VideoCapture, dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_count <= 0 or width <= 0 or height <= 0 or fps <= 0:
        capture.release()
        raise RuntimeError(
            f"Invalid video properties: {width}x{height}, {fps} FPS, "
            f"{frame_count} frames ({video_path})"
        )
    fps_matches_target = abs(fps - FPS_EXPECTED) <= FPS_TOLERANCE
    if not fps_matches_target and not allow_non_20_fps:
        capture.release()
        raise ValueError(
            f"Expected a {FPS_EXPECTED:g} FPS video, got {fps:g} FPS: {video_path}"
        )
    if not fps_matches_target:
        print(
            f"[WARNING] Processing every original frame at {fps:g} FPS "
            f"(target is {FPS_EXPECTED:g}); no resampling: {video_path}",
            file=sys.stderr,
            flush=True,
        )
    if frame_count != len(frame_rows):
        capture.release()
        raise ValueError(
            f"Video has {frame_count} frames but frame CSV has {len(frame_rows)} "
            f"rows: {video_path}"
        )

    return capture, {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "fps_matches_target": fps_matches_target,
    }


def landmark_confidence(landmark) -> float:
    value = landmark.visibility
    if value is None:
        value = landmark.presence
    if value is None:
        value = 0.0
    confidence = float(value)
    if not np.isfinite(confidence):
        raise ValueError("MediaPipe produced a non-finite landmark confidence")
    return confidence


def pose_keypoints(
    landmarks: list, width: int, height: int
) -> tuple[list[float], list[float]]:
    if len(landmarks) != len(MEDIAPIPE_KEYPOINTS):
        raise ValueError(
            "MediaPipe output must contain 33 landmarks; "
            f"got {len(landmarks)}"
        )

    points = []
    for landmark in landmarks:
        values = (
            float(landmark.x) * width,
            float(landmark.y) * height,
            landmark_confidence(landmark),
        )
        if not np.isfinite(values).all():
            raise ValueError("MediaPipe produced non-finite landmark coordinates")
        points.append(values)

    native = [value for point in points for value in point]
    coco = [
        value
        for index in COCO_FROM_MEDIAPIPE
        for value in points[index]
    ]
    return native, coco


def output_paths(
    output_dir: Path, stem: str
) -> tuple[Path, Path, Path, Path]:
    return (
        output_dir / f"{stem}_pose.json",
        output_dir / f"{stem}_pose33.json",
        output_dir / f"{stem}_pose_frames.csv",
        output_dir / f"{stem}_pose_metadata.json",
    )


def extract_video(
    landmarker,
    video_path: Path,
    frames_csv: Path,
    output_dir: Path,
    stem: str,
    model_path: Path,
    max_poses: int,
    max_frames: int | None = None,
    overwrite: bool = False,
    allow_non_20_fps: bool = False,
) -> tuple[Path, Path, Path, Path]:
    import mediapipe as mp

    frame_rows = read_frame_map(frames_csv)
    capture, video_info = check_video(
        video_path, frame_rows, allow_non_20_fps=allow_non_20_fps
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        capture.release()
        raise
    pose_path, pose33_path, pose_frames_path, metadata_path = output_paths(
        output_dir, stem
    )
    outputs = (pose_path, pose33_path, pose_frames_path, metadata_path)
    if not overwrite and any(path.exists() for path in outputs):
        capture.release()
        raise FileExistsError(
            "Skeleton output already exists; choose another output directory or "
            f"use --overwrite: {', '.join(str(path) for path in outputs if path.exists())}"
        )

    frames_to_process = min(
        video_info["frame_count"],
        max_frames if max_frames is not None else video_info["frame_count"],
    )
    temp_pose = pose_path.with_name(pose_path.name + ".tmp")
    temp_pose33 = pose33_path.with_name(pose33_path.name + ".tmp")
    temp_frames = pose_frames_path.with_name(pose_frames_path.name + ".tmp")
    temp_metadata = metadata_path.with_name(metadata_path.name + ".tmp")
    try:
        with temp_pose.open("w", encoding="utf-8", newline="\n") as pose_file, \
                temp_pose33.open("w", encoding="utf-8", newline="\n") as pose33_file, \
                temp_frames.open("w", encoding="utf-8", newline="") as frames_file:
            pose_file.write("{\n")
            pose33_file.write("{\n")
            frame_writer = csv.DictWriter(frames_file, fieldnames=FRAME_CSV_FIELDS)
            frame_writer.writeheader()

            for frame_idx in range(frames_to_process):
                ok, bgr_frame = capture.read()
                if not ok or bgr_frame is None:
                    raise RuntimeError(
                        f"Failed reading frame {frame_idx} from {video_path}"
                    )

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = round(frame_idx * 1000.0 / video_info["fps"])
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                native_poses = []
                coco_poses = []
                for landmarks in result.pose_landmarks:
                    native, coco = pose_keypoints(
                        landmarks, video_info["width"], video_info["height"]
                    )
                    native_poses.append(native)
                    coco_poses.append(coco)

                frame_key = f"frame{frame_idx + 1:05d}"
                people = {
                    f"person{person_idx}": keypoints
                    for person_idx, keypoints in enumerate(coco_poses, start=1)
                }
                people33 = {
                    f"person{person_idx}": keypoints
                    for person_idx, keypoints in enumerate(native_poses, start=1)
                }
                if frame_idx:
                    pose_file.write(",\n")
                    pose33_file.write(",\n")
                json.dump(frame_key, pose_file, ensure_ascii=True)
                pose_file.write(": ")
                json.dump(people, pose_file, allow_nan=False, separators=(",", ":"))
                json.dump(frame_key, pose33_file, ensure_ascii=True)
                pose33_file.write(": ")
                json.dump(
                    people33, pose33_file, allow_nan=False, separators=(",", ":")
                )

                frame_row = frame_rows[frame_idx]
                frame_writer.writerow({
                    "frame_key": frame_key,
                    "frame_idx": frame_idx,
                    "timestamp_utc_ms": frame_row["timestamp_utc_ms"],
                    "capture_utc_ms": frame_row["capture_utc_ms"],
                    "dup": frame_row["dup"],
                    "person_count": len(people),
                })
                if (frame_idx + 1) % 100 == 0 or frame_idx + 1 == frames_to_process:
                    print(
                        f"[{stem}] {frame_idx + 1}/{frames_to_process} frames",
                        flush=True,
                    )
            pose_file.write("\n}\n")
            pose33_file.write("\n}\n")

        mediapipe_version = importlib.metadata.version("mediapipe")
        metadata = {
            "schema": "mediapipe_pose_landmarker_coco17_and_33",
            "pose_model": "MediaPipe Pose Landmarker",
            "mediapipe_version": mediapipe_version,
            "model_file": str(model_path),
            "keypoint_format": "MediaPipe 33 landmarks and projected COCO-17",
            "keypoint_order": list(COCO_KEYPOINTS),
            "native_33_keypoint_order": list(MEDIAPIPE_KEYPOINTS),
            "coco17_source_indices": list(COCO_FROM_MEDIAPIPE),
            "values_per_keypoint": [
                "x_pixel",
                "y_pixel",
                "visibility_or_presence",
            ],
            "confidence_semantics": (
                "MediaPipe visibility; falls back to presence, then 0. "
                "Not equivalent to OpenPifPaf confidence."
            ),
            "coordinate_system": (
                "image pixel coordinates in the original video frame; "
                "MediaPipe normalized x/y scaled by frame width/height"
            ),
            "frame_key_indexing": "1-based; frame00001 corresponds to frame_idx 0",
            "source_video": str(video_path),
            "source_frames_csv": str(frames_csv),
            "pose_json": pose_path.name,
            "pose33_json": pose33_path.name,
            "frame_map_csv": pose_frames_path.name,
            "video": video_info,
            "expected_fps": FPS_EXPECTED,
            "fps_matches_target": video_info["fps_matches_target"],
            "fps_deviation_was_allowed": allow_non_20_fps,
            "source_frame_count": video_info["frame_count"],
            "processed_frame_count": frames_to_process,
            "complete": frames_to_process == video_info["frame_count"],
            "preserves_all_frames": True,
            "preserves_duplicate_frames": True,
            "max_poses": max_poses,
            "person_order": "order returned by MediaPipe",
            "no_detection_frame": "empty object for the frame key",
        }
        with temp_metadata.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(metadata, file, indent=2, ensure_ascii=False)
            file.write("\n")

        temp_pose.replace(pose_path)
        temp_pose33.replace(pose33_path)
        temp_frames.replace(pose_frames_path)
        temp_metadata.replace(metadata_path)
    except Exception:
        capture.release()
        raise
    finally:
        if capture.isOpened():
            capture.release()

    return outputs


def session_inputs(session_dir: Path) -> tuple[Path, Path, str, str]:
    session_match = re.fullmatch(r"session_(\d{2})", session_dir.name)
    subject_match = re.fullmatch(r"subject_\d{3}", session_dir.parent.name)
    if not session_match or not subject_match:
        raise ValueError(
            f"Expected data/raw/subject_NNN/session_SS, got {session_dir}"
        )
    stem = f"{session_dir.parent.name}_{session_dir.name}"
    video_path = session_dir / "video" / f"{stem}.mp4"
    frames_csv = session_dir / "video" / f"{stem}_frames.csv"
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if not frames_csv.is_file():
        raise FileNotFoundError(frames_csv)
    return video_path, frames_csv, session_dir.parent.name, session_dir.name


def load_landmarker(model_path: Path, max_poses: int):
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is required. Install it in this Python environment with "
            "`python -m pip install mediapipe`."
        ) from exc
    if not model_path.is_file():
        raise FileNotFoundError(
            "MediaPipe Pose Landmarker model not found: "
            f"{model_path}. Download pose_landmarker_lite.task from "
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        )

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=max_poses,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    return landmarker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe Pose Landmarker 33 landmarks plus COCO-17 "
            "projection, preserving 20 FPS frame/timestamp alignment."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--session-dir", type=Path,
                      help="One session folder, e.g. data/raw/subject_001/session_01")
    mode.add_argument("--all", action="store_true",
                      help="Process canonical subject_NNN/session_SS folders under --input-root")
    parser.add_argument("--input-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/pose_landmarker_lite.task"),
        help="MediaPipe Pose Landmarker task model file",
    )
    parser.add_argument("--max-poses", type=int, default=1,
                        help="Maximum number of people to detect per frame (default: 1)")
    parser.add_argument(
        "--allow-non-20-fps",
        action="store_true",
        help=(
            "Process every original frame even if the video FPS differs from "
            "20; output metadata records the actual FPS and no resampling occurs"
        ),
    )
    parser.add_argument("--max-frames", type=int,
                        help="Process only the first N frames for a pilot; metadata marks output incomplete")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace the three output files for a session")
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if args.max_frames is not None and args.max_frames <= 0:
        raise SystemExit("--max-frames must be a positive integer")
    if args.max_poses <= 0:
        raise SystemExit("--max-poses must be a positive integer")

    if args.all:
        session_dirs = sorted(
            path
            for path in args.input_root.glob(
                "subject_[0-9][0-9][0-9]/session_[0-9][0-9]"
            )
            if path.is_dir()
        )
        if not session_dirs:
            raise FileNotFoundError(f"No canonical sessions found under {args.input_root}")
    else:
        session_dirs = [args.session_dir]

    failures = []
    for session_dir in session_dirs:
        landmarker = None
        try:
            video_path, frames_csv, subject_id, session_id = session_inputs(session_dir)
            output_dir = args.output_root / subject_id / session_id / "skeleton"
            stem = f"{subject_id}_{session_id}"
            landmarker = load_landmarker(args.model, args.max_poses)
            outputs = extract_video(
                landmarker,
                video_path,
                frames_csv,
                output_dir,
                stem,
                args.model,
                args.max_poses,
                max_frames=args.max_frames,
                overwrite=args.overwrite,
                allow_non_20_fps=args.allow_non_20_fps,
            )
            print("[Saved] " + " | ".join(str(path) for path in outputs))
        except Exception as exc:
            failures.append((session_dir, exc))
            print(f"[ERROR] {session_dir}: {exc}", file=sys.stderr)
        finally:
            if landmarker is not None:
                landmarker.close()

    if failures:
        print(f"Completed with {len(failures)} failed session(s).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
