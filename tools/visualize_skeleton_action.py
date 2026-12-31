"""Render one annotated action with MediaPipe-33 and COCO-17 pose overlays."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2


COCO17_CONNECTIONS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

MEDIAPIPE33_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)

PERSON_COLORS = (
    (70, 220, 70),
    (40, 190, 255),
    (255, 170, 40),
    (220, 80, 220),
)


def read_annotation(path: Path, instance_id: str) -> dict[str, str]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "instance_id", "class_name", "rep", "start_ms", "end_ms", "status",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{path} lacks columns: {', '.join(sorted(missing))}"
            )
        matches = [
            row for row in reader
            if row["instance_id"].strip().lstrip("0") == instance_id.lstrip("0")
            and row["status"].strip() in {"valid", "deviation"}
        ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one valid/deviation annotation for instance "
            f"{instance_id}, found {len(matches)} in {path}"
        )
    row = matches[0]
    try:
        start_ms = int(row["start_ms"])
        end_ms = int(row["end_ms"])
    except ValueError as exc:
        raise ValueError(f"Invalid annotation time for action {instance_id}") from exc
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError(
            f"Invalid action interval for instance {instance_id}: "
            f"{start_ms}..{end_ms} ms"
        )
    return row


def read_pose_frames(path: Path) -> list[dict[str, int | str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "frame_key", "frame_idx", "timestamp_utc_ms", "person_count",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{path} lacks columns: {', '.join(sorted(missing))}"
            )
        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                frame_idx = int(row["frame_idx"])
                timestamp = int(row["timestamp_utc_ms"])
                person_count = int(row["person_count"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value in {path}:{line_number}") from exc
            if frame_idx != len(rows):
                raise ValueError(
                    f"frame_idx must start at zero and be contiguous in {path}; "
                    f"row {line_number} has {frame_idx}"
                )
            expected_key = f"frame{frame_idx + 1:05d}"
            if row["frame_key"] != expected_key:
                raise ValueError(
                    f"Unexpected frame_key in {path}:{line_number}: "
                    f"{row['frame_key']!r}, expected {expected_key!r}"
                )
            rows.append({
                "frame_key": row["frame_key"],
                "frame_idx": frame_idx,
                "timestamp_utc_ms": timestamp,
                "person_count": person_count,
            })
    if not rows:
        raise ValueError(f"No frame records in {path}")
    return rows


def load_pose_json(path: Path, point_count: int) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Pose file not found: {path}. Run tools\\extract_skeleton.py first."
        )
    with path.open("r", encoding="utf-8") as file:
        pose_data = json.load(file)
    if not isinstance(pose_data, dict):
        raise ValueError(f"Pose JSON root must be an object: {path}")
    for frame_key, people in pose_data.items():
        if not isinstance(people, dict):
            raise ValueError(f"Pose frame {frame_key} must contain a person object")
        for person_id, values in people.items():
            if not isinstance(values, list) or len(values) != point_count * 3:
                raise ValueError(
                    f"{path}: {frame_key}/{person_id} must have "
                    f"{point_count * 3} values; got "
                    f"{len(values) if isinstance(values, list) else 'non-list'}"
                )
    return pose_data


def draw_pose(
    frame,
    people: dict,
    point_count: int,
    connections: tuple[tuple[int, int], ...],
    confidence_threshold: float,
) -> None:
    height, width = frame.shape[:2]
    for person_index, values in enumerate(people.values()):
        color = PERSON_COLORS[person_index % len(PERSON_COLORS)]
        points = []
        visible = []
        for point_index in range(point_count):
            x, y, confidence = values[point_index * 3:point_index * 3 + 3]
            x, y, confidence = float(x), float(y), float(confidence)
            valid = (
                math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(confidence)
                and confidence >= confidence_threshold
                and 0 <= x < width
                and 0 <= y < height
            )
            points.append((round(x), round(y)) if valid else None)
            visible.append(valid)

        for start, end in connections:
            if visible[start] and visible[end]:
                cv2.line(
                    frame, points[start], points[end], color,
                    thickness=4, lineType=cv2.LINE_AA,
                )
        for point in points:
            if point is not None:
                cv2.circle(frame, point, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)


def render_action_video(
    video_path: Path,
    pose_frames: list[dict[str, int | str]],
    pose_data: dict,
    output_path: Path,
    title: str,
    point_count: int,
    connections: tuple[tuple[int, int], ...],
    start_ms: int,
    end_ms: int,
    fps: float,
    confidence_threshold: float,
    overwrite: bool,
) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists: {output_path}. Use --overwrite to replace it."
        )

    video_origin_ms = int(pose_frames[0]["timestamp_utc_ms"])
    selected_rows = [
        row for row in pose_frames
        if start_ms
        <= int(row["timestamp_utc_ms"]) - video_origin_ms
        < end_ms
    ]
    if not selected_rows:
        raise ValueError(
            f"No pose frames fall in the requested action interval "
            f"{start_ms}..{end_ms} ms"
        )
    missing = [
        row["frame_key"] for row in selected_rows
        if row["frame_key"] not in pose_data
    ]
    if missing:
        raise ValueError(
            f"Pose JSON does not cover the whole action interval; "
            f"missing {len(missing)} frame(s), starting at {missing[0]}"
        )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")
    video_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if len(pose_frames) > video_frame_count:
        capture.release()
        raise ValueError(
            f"Pose map has {len(pose_frames)} frames, more than the source "
            f"video's {video_frame_count} frames"
        )
    if not math.isclose(source_fps, fps, abs_tol=0.1):
        capture.release()
        raise ValueError(
            f"Video FPS {source_fps:g} does not match pose metadata {fps:g}"
        )

    first_idx = int(selected_rows[0]["frame_idx"])
    last_idx = int(selected_rows[-1]["frame_idx"])
    temp_path = output_path.with_name(
        f"{output_path.stem}.tmp{output_path.suffix}"
    )
    writer = None
    written = 0
    try:
        writer = cv2.VideoWriter(
            str(temp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {temp_path}")

        selected_by_idx = {
            int(row["frame_idx"]): row for row in selected_rows
        }
        for frame_idx in range(last_idx + 1):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Cannot decode source video frame {frame_idx}: {video_path}"
                )
            if frame_idx < first_idx:
                continue
            row = selected_by_idx.get(frame_idx)
            if row is None:
                continue
            key = str(row["frame_key"])
            draw_pose(
                frame,
                pose_data[key],
                point_count,
                connections,
                confidence_threshold,
            )
            elapsed_ms = int(row["timestamp_utc_ms"]) - video_origin_ms
            caption = f"{title} | {elapsed_ms / 1000:.2f}s"
            cv2.rectangle(frame, (12, 12), (min(width - 12, 780), 52), (0, 0, 0), -1)
            cv2.putText(
                frame, caption, (24, 39),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            written += 1
        writer.release()
        writer = None
        capture.release()

        if written != len(selected_rows):
            raise RuntimeError(
                f"Wrote {written} frames; expected {len(selected_rows)}"
            )
        if not temp_path.is_file() or temp_path.stat().st_size == 0:
            raise RuntimeError(f"Output video was not created: {temp_path}")
        temp_path.replace(output_path)
    except Exception:
        if writer is not None:
            writer.release()
        capture.release()
        if temp_path.exists():
            temp_path.unlink()
        raise
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cut one annotated action and render two MP4 overlays: "
            "MediaPipe 33 landmarks and projected COCO-17."
        )
    )
    parser.add_argument("--session-dir", required=True, type=Path)
    parser.add_argument("--instance-id", required=True,
                        help="Action instance ID from the annotation CSV, e.g. 001")
    parser.add_argument("--pose-dir", type=Path,
                        help="Folder containing *_pose*.json and *_pose_frames.csv")
    parser.add_argument("--annotation-csv", type=Path,
                        help="Defaults to final annotation CSV, then draft CSV")
    parser.add_argument("--output-dir", type=Path,
                        help="Defaults to a visualizations folder beside the pose files")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise SystemExit("--confidence-threshold must be between 0 and 1")

    session_dir = args.session_dir
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Session folder does not exist: {session_dir}")
    subject_id = session_dir.parent.name
    session_id = session_dir.name
    stem = f"{subject_id}_{session_id}"
    video_path = session_dir / "video" / f"{stem}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    annotation_csv = args.annotation_csv
    if annotation_csv is None:
        annotation_dir = session_dir / "annotation"
        final_csv = annotation_dir / f"{stem}_annotation.csv"
        draft_csv = annotation_dir / f"{stem}_annotation_draft.csv"
        annotation_csv = final_csv if final_csv.is_file() else draft_csv
    if not annotation_csv.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {annotation_csv}")
    annotation = read_annotation(annotation_csv, args.instance_id)

    pose_dir = args.pose_dir or (
        Path("data/processed") / subject_id / session_id / "skeleton"
    )
    pose17_path = pose_dir / f"{stem}_pose.json"
    pose33_path = pose_dir / f"{stem}_pose33.json"
    pose_frames_path = pose_dir / f"{stem}_pose_frames.csv"
    metadata_path = pose_dir / f"{stem}_pose_metadata.json"
    for path in (pose17_path, pose33_path, pose_frames_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required pose output missing: {path}. "
                "Run tools\\extract_skeleton.py for this session first."
            )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    if metadata.get("schema") != "mediapipe_pose_landmarker_coco17_and_33":
        raise ValueError(
            f"Unsupported pose metadata schema: {metadata.get('schema')!r}"
        )
    fps = float(metadata["video"]["fps"])
    pose_frames = read_pose_frames(pose_frames_path)
    if len(pose_frames) != int(metadata["processed_frame_count"]):
        raise ValueError(
            "Pose-frame CSV row count does not match metadata processed_frame_count"
        )
    pose17 = load_pose_json(pose17_path, 17)
    pose33 = load_pose_json(pose33_path, 33)

    output_dir = args.output_dir or (pose_dir / "visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", annotation["class_name"]).strip("_")
    rep = re.sub(r"[^A-Za-z0-9_-]+", "_", annotation["rep"]).strip("_")
    base = f"{stem}_action_{args.instance_id}_{safe_name}_rep_{rep}"
    outputs = (
        (
            output_dir / f"{base}_pose33.mp4",
            pose33,
            33,
            MEDIAPIPE33_CONNECTIONS,
            "MediaPipe 33",
        ),
        (
            output_dir / f"{base}_pose17.mp4",
            pose17,
            17,
            COCO17_CONNECTIONS,
            "COCO-17 (projected)",
        ),
    )
    for output_path, pose_data, point_count, connections, label in outputs:
        count = render_action_video(
            video_path=video_path,
            pose_frames=pose_frames,
            pose_data=pose_data,
            output_path=output_path,
            title=(
                f"{annotation['class_name']} rep {annotation['rep']} "
                f"| {label}"
            ),
            point_count=point_count,
            connections=connections,
            start_ms=int(annotation["start_ms"]),
            end_ms=int(annotation["end_ms"]),
            fps=fps,
            confidence_threshold=args.confidence_threshold,
            overwrite=args.overwrite,
        )
        print(f"[Saved] {output_path} ({count} frames, {count / fps:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
