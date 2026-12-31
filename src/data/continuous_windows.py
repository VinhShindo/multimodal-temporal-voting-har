"""Fixed-window indexing and timeline labels for untrimmed MMAct recordings."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.inference.sliding_window import generate_windows


BACKGROUND_LABEL = "background"
IGNORE_INDEX = -100
TOKEN_COUNT = 8
MINIMUM_IMU_VALID_FRACTION = 0.8


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    class_id: int | None


def _read_intervals(session_dir: Path, num_classes: int) -> list[Interval]:
    intervals: list[Interval] = []
    annotation_path = session_dir / "annotation.csv"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotations: {annotation_path}")

    with annotation_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"start_sec", "end_sec", "class_id"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid annotation columns in {annotation_path}")
        for line_number, row in enumerate(reader, start=2):
            start = float(row["start_sec"])
            end = float(row["end_sec"])
            class_id = int(row["class_id"])
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                raise ValueError(f"Invalid interval at {annotation_path}:{line_number}")
            if not 0 <= class_id < num_classes:
                raise ValueError(
                    f"Class ID {class_id} outside [0, {num_classes - 1}] at "
                    f"{annotation_path}:{line_number}"
                )
            intervals.append(Interval(start, end, class_id))

    ignored_path = session_dir / "ignored_annotation.csv"
    if ignored_path.is_file():
        with ignored_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if not {"start_sec", "end_sec"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Invalid ignored-annotation columns in {ignored_path}")
            for line_number, row in enumerate(reader, start=2):
                start = float(row["start_sec"])
                end = float(row["end_sec"])
                if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                    raise ValueError(
                        f"Invalid interval at {ignored_path}:{line_number}"
                    )
                intervals.append(Interval(start, end, None))
    return intervals


def label_interval(
    start: float,
    end: float,
    intervals: list[Interval],
    background_class_id: int,
) -> int:
    """Choose the time-majority class; ties and dominant ignored time are masked."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError(f"Invalid label interval [{start}, {end}]")

    boundaries = {start, end}
    for interval in intervals:
        left = max(start, interval.start)
        right = min(end, interval.end)
        if right > left:
            boundaries.add(left)
            boundaries.add(right)

    known_duration: Counter[int] = Counter()
    ignored_duration = 0.0
    ordered = sorted(boundaries)
    for left, right in zip(ordered, ordered[1:]):
        if right <= left:
            continue
        midpoint = (left + right) / 2.0
        active = {
            interval.class_id
            for interval in intervals
            if interval.start <= midpoint < interval.end
        }
        if not active:
            known_duration[background_class_id] += right - left
        elif None in active or len(active) > 1:
            ignored_duration += right - left
        else:
            known_duration[next(iter(active))] += right - left

    if not known_duration:
        return IGNORE_INDEX
    best_duration = max(known_duration.values())
    winners = [
        class_id for class_id, duration in known_duration.items()
        if math.isclose(duration, best_duration, rel_tol=1e-9, abs_tol=1e-9)
    ]
    if len(winners) != 1 or ignored_duration >= best_duration:
        return IGNORE_INDEX
    return winners[0]


def label_window_tokens(
    start: float,
    end: float,
    intervals: list[Interval],
    background_class_id: int,
    token_count: int = TOKEN_COUNT,
) -> tuple[int, ...]:
    if token_count < 1:
        raise ValueError("token_count must be positive")
    token_width = (end - start) / token_count
    relevant_intervals = [
        interval for interval in intervals
        if interval.start < end and interval.end > start
    ]
    return tuple(
        label_interval(
            start + index * token_width,
            start + (index + 1) * token_width,
            relevant_intervals,
            background_class_id,
        )
        for index in range(token_count)
    )


def label_window_boundaries(
    start: float,
    end: float,
    intervals: list[Interval],
    token_count: int = TOKEN_COUNT,
) -> tuple[tuple[int, int], ...]:
    """Assign action starts/ends to the token bins that contain them."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError(f"Invalid boundary interval [{start}, {end}]")
    if token_count < 1:
        raise ValueError("token_count must be positive")

    token_width = (end - start) / token_count
    targets = np.zeros((token_count, 2), dtype=np.int64)
    for interval in intervals:
        if interval.class_id is None:
            continue
        if start <= interval.start < end:
            token = min(token_count - 1, int((interval.start - start) / token_width))
            targets[token, 0] = 1
        if start < interval.end <= end:
            token = min(
                token_count - 1,
                max(0, math.ceil((interval.end - start) / token_width) - 1),
            )
            targets[token, 1] = 1
    return tuple((int(row[0]), int(row[1])) for row in targets)


def _window_class(token_labels: tuple[int, ...]) -> int:
    valid = [label for label in token_labels if label != IGNORE_INDEX]
    if not valid:
        return IGNORE_INDEX
    counts = Counter(valid)
    best_count = max(counts.values())
    winners = [label for label, count in counts.items() if count == best_count]
    return winners[0] if len(winners) == 1 else IGNORE_INDEX


def _session_plan(sessions_root: Path, num_classes: int) -> tuple[list[dict], dict]:
    if not sessions_root.is_dir():
        raise FileNotFoundError(f"Sessions directory not found: {sessions_root}")
    sessions = []
    skipped: Counter[str] = Counter()
    group_splits: dict[tuple[str, str, str], str] = {}

    for session_dir in sorted(path for path in sessions_root.iterdir() if path.is_dir()):
        metadata_path = session_dir / "metadata.json"
        if not metadata_path.is_file():
            skipped["missing_metadata"] += 1
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        split = metadata.get("source_split")
        if split not in {"train", "val"}:
            skipped["not_source_train_or_val"] += 1
            continue

        asset_names = ("video.mp4", "skeleton.npy", "imu.npy", "annotation.csv")
        missing = [name for name in asset_names if not (session_dir / name).is_file()]
        if missing:
            skipped["missing_" + "+".join(missing)] += 1
            continue

        duration = float(metadata.get("duration_sec", 0.0))
        fps = float(metadata.get("fps", 0.0))
        imu_hz = float(
            metadata.get("imu_stats", {}).get("sampling_rate_hz", 0.0)
        )
        if (not math.isfinite(duration) or duration <= 0
                or not math.isfinite(fps) or fps <= 0
                or not math.isfinite(imu_hz) or imu_hz <= 0):
            raise ValueError(f"Invalid timing metadata in {metadata_path}")

        intervals = _read_intervals(session_dir, num_classes)
        group = (
            str(metadata.get("subject", "")),
            str(metadata.get("scene", "")),
            str(metadata.get("session", "")),
        )
        prior_split = group_splits.setdefault(group, split)
        if prior_split != split:
            raise ValueError(
                f"Recording group {group} appears in both {prior_split} and {split}"
            )
        sessions.append({
            "directory": session_dir,
            "metadata": metadata,
            "split": split,
            "duration": duration,
            "fps": fps,
            "imu_hz": imu_hz,
            "imu_valid_mask_path": (
                session_dir / str(metadata["imu_valid_mask_file"])
                if metadata.get("imu_valid_mask_file") else None
            ),
            "intervals": intervals,
        })

    if not sessions:
        raise ValueError(f"No complete source-split sessions found in {sessions_root}")
    if not any(item["split"] == "train" for item in sessions):
        raise ValueError("No complete source-train sessions found")
    if not any(item["split"] == "val" for item in sessions):
        raise ValueError("No complete source-val sessions found")
    return sessions, dict(skipped)


def _manifest_fields(token_count: int) -> list[str]:
    return [
        "clip_id", "rgb_path", "skeleton_path", "imu_path", "class_id",
        "imu_valid_mask_path",
        "subject", "scene", "session", "action", "source_session",
        "source_split", "start_sec", "end_sec", "duration_sec", "fps",
        "imu_hz", "window_sec", "step_sec",
        *(f"token_{index}" for index in range(token_count)),
        *(f"boundary_{index}_{edge}" for index in range(token_count)
          for edge in ("start", "end")),
    ]


def prepare_untrimmed_windows(
    sessions_root: Path,
    output_root: Path,
    window_sec: float = 5.0,
    step_sec: float = 0.5,
    num_classes: int = 35,
    token_count: int = TOKEN_COUNT,
) -> dict:
    """Write lightweight fixed-window manifests without copying sensor/video data."""
    if not math.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("window_sec must be positive")
    if not math.isfinite(step_sec) or step_sec <= 0:
        raise ValueError("step_sec must be positive")
    if num_classes <= 0 or token_count <= 0:
        raise ValueError("num_classes and token_count must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_root}; choose a new path"
        )

    sessions, skipped = _session_plan(sessions_root, num_classes)
    output_root.mkdir(parents=True, exist_ok=True)
    fields = _manifest_fields(token_count)
    counts = Counter()
    session_counts = Counter()
    manifest_paths = {
        split: output_root / f"{split}.csv" for split in ("train", "val")
    }

    with (
        manifest_paths["train"].open("w", newline="", encoding="utf-8") as train_stream,
        manifest_paths["val"].open("w", newline="", encoding="utf-8") as val_stream,
    ):
        writers = {
            "train": csv.DictWriter(train_stream, fieldnames=fields),
            "val": csv.DictWriter(val_stream, fieldnames=fields),
        }
        for writer in writers.values():
            writer.writeheader()

        for item in sessions:
            session_dir = item["directory"]
            metadata = item["metadata"]
            session_id = str(metadata.get("recording_id", session_dir.name))
            session_counts[item["split"]] += 1
            mask_path = item["imu_valid_mask_path"]
            mask = None
            if mask_path is not None:
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Missing IMU validity mask: {mask_path}")
                mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
                if mask.ndim != 1 or len(mask) == 0:
                    raise ValueError(f"Invalid IMU validity mask: {mask_path}")
            for window in generate_windows(item["duration"], window_sec, step_sec):
                if mask is not None:
                    start_idx = max(0, min(
                        int(math.floor(window.start * item["imu_hz"])),
                        len(mask) - 1,
                    ))
                    end_idx = max(start_idx + 1, min(
                        int(math.ceil(window.end * item["imu_hz"])),
                        len(mask),
                    ))
                    valid_fraction = float(
                        np.asarray(mask[start_idx:end_idx], dtype=np.float32).mean()
                    )
                    if valid_fraction < MINIMUM_IMU_VALID_FRACTION:
                        counts[f"{item['split']}_invalid_imu_windows"] += 1
                        continue
                token_labels = label_window_tokens(
                    window.start, window.end, item["intervals"],
                    num_classes, token_count,
                )
                boundary_labels = label_window_boundaries(
                    window.start, window.end, item["intervals"], token_count
                )
                class_id = _window_class(token_labels)
                if class_id == IGNORE_INDEX:
                    counts[f"{item['split']}_ignored_windows"] += 1
                    continue
                row = {
                    "clip_id": f"{session_id}__window{window.window_id:06d}",
                    "rgb_path": str((session_dir / "video.mp4").resolve()),
                    "skeleton_path": str((session_dir / "skeleton.npy").resolve()),
                    "imu_path": str((session_dir / "imu.npy").resolve()),
                    "imu_valid_mask_path": (
                        str(mask_path.resolve()) if mask_path is not None else ""
                    ),
                    "class_id": class_id,
                    "subject": metadata.get("subject", ""),
                    "scene": metadata.get("scene", ""),
                    "session": metadata.get("session", ""),
                    "action": BACKGROUND_LABEL if class_id == num_classes else
                    str(metadata.get("class_names", [])[class_id])
                    if class_id < len(metadata.get("class_names", []))
                    else str(class_id),
                    "source_session": session_id,
                    "source_split": item["split"],
                    "start_sec": f"{window.start:.6f}",
                    "end_sec": f"{window.end:.6f}",
                    "duration_sec": f"{item['duration']:.6f}",
                    "fps": f"{item['fps']:.8f}",
                    "imu_hz": f"{item['imu_hz']:.8f}",
                    "window_sec": f"{window_sec:.6f}",
                    "step_sec": f"{step_sec:.6f}",
                }
                row.update({
                    f"token_{index}": label
                    for index, label in enumerate(token_labels)
                })
                row.update({
                    f"boundary_{index}_{edge}": boundary_labels[index][edge_index]
                    for index in range(token_count)
                    for edge_index, edge in enumerate(("start", "end"))
                })
                writers[item["split"]].writerow(row)
                counts[item["split"]] += 1

    summary = {
        "protocol": "x_session_untrimmed",
        "window_sec": window_sec,
        "step_sec": step_sec,
        "token_count": token_count,
        "background_class_id": num_classes,
        "ignore_index": IGNORE_INDEX,
        "sessions": dict(session_counts),
        "windows": dict(counts),
        "candidate_windows": {
            split: sum(
                counts[key] for key in (
                    split, f"{split}_ignored_windows",
                    f"{split}_invalid_imu_windows",
                )
            )
            for split in ("train", "val")
        },
        "skipped_sessions": skipped,
        "manifests": {key: str(path.resolve()) for key, path in manifest_paths.items()},
    }
    (output_root / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
