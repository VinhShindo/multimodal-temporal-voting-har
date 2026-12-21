"""Readers and alignment helpers for raw MMAct untrimmed recordings."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import yaml


@dataclass(frozen=True)
class UntrimmedRecording:
    split: str
    start_time: datetime
    end_time: datetime
    relative_dir: PurePosixPath
    camera: str
    subject: str
    scene: str
    session: str

    @property
    def recording_id(self) -> str:
        return "_".join(
            (self.camera, self.subject, self.scene, self.session)
        )

    @property
    def duration_from_split(self) -> float:
        return (self.end_time - self.start_time).total_seconds()

    def video_path(self, raw_root: Path) -> Path:
        return (
            raw_root / "video" / Path(*self.relative_dir.parts)
            / f"{self.end_time:%Y%m%d-%H%M%S}.mp4"
        )

    def annotation_path(self, raw_root: Path) -> Path:
        return (
            raw_root / "annotation" / self.relative_dir.parts[0]
            / self.subject / self.scene / self.session
            / f"{self.subject}_{self.scene}_{self.session}.txt"
        )

    def sensor_dir(self, raw_root: Path, sensor_type: str) -> Path:
        return (
            raw_root / "sensor" / self.relative_dir.parts[0] / sensor_type
            / self.subject / self.scene / self.session
        )


@dataclass(frozen=True)
class AnnotationSegment:
    start_sec: float
    end_sec: float
    label: str
    class_id: int | None


def parse_recording_time(value: str) -> datetime:
    for fmt in ("%Y%m%d-%H%M%S", "%Y%m%d_%H:%M:%S.%f"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported MMAct timestamp: {value!r}")


def _numeric_id(value: str, prefix: str) -> int:
    if not value.startswith(prefix):
        raise ValueError(f"Expected {prefix}<number>, got {value!r}")
    try:
        return int(value[len(prefix):])
    except ValueError as error:
        raise ValueError(f"Expected {prefix}<number>, got {value!r}") from error


def read_xsession_split(
    raw_root: Path,
    split: str,
    cameras: Iterable[str] | None = None,
    subjects: Iterable[str] | None = None,
    scenes: Iterable[str] | None = None,
    sessions: Iterable[str] | None = None,
) -> list[UntrimmedRecording]:
    """Read one raw x-session list and apply exact metadata filters."""
    split_path = raw_root / "splits" / f"untrimmed_x-session_{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing untrimmed split list: {split_path}")

    filters = {
        "camera": set(cameras) if cameras else None,
        "subject": set(subjects) if subjects else None,
        "scene": set(scenes) if scenes else None,
        "session": set(sessions) if sessions else None,
    }
    recordings: list[UntrimmedRecording] = []
    with split_path.open(newline="", encoding="utf-8") as stream:
        for line_number, row in enumerate(csv.reader(stream), start=1):
            if len(row) != 3:
                raise ValueError(
                    f"{split_path}:{line_number}: expected 3 columns, "
                    f"got {len(row)}"
                )
            start_time = parse_recording_time(row[0])
            end_time = parse_recording_time(row[1])
            if end_time <= start_time:
                raise ValueError(
                    f"{split_path}:{line_number}: end timestamp must follow start"
                )

            relative_dir = PurePosixPath(row[2].strip().strip("/"))
            parts = relative_dir.parts
            if len(parts) != 5 or parts[0] != "trainval":
                raise ValueError(
                    f"{split_path}:{line_number}: unexpected recording path "
                    f"{row[2]!r}"
                )
            camera, subject, scene, session = parts[1:]
            _numeric_id(camera, "cam")
            _numeric_id(subject, "subject")
            _numeric_id(scene, "scene")
            _numeric_id(session, "session")
            values = {
                "camera": camera,
                "subject": subject,
                "scene": scene,
                "session": session,
            }
            if any(
                filters[key] is not None and values[key] not in filters[key]
                for key in filters
            ):
                continue
            recordings.append(UntrimmedRecording(
                split=split,
                start_time=start_time,
                end_time=end_time,
                relative_dir=relative_dir,
                camera=camera,
                subject=subject,
                scene=scene,
                session=session,
            ))
    return recordings


def load_class_mapping(classes_path: Path) -> tuple[list[str], dict[str, int]]:
    config = yaml.safe_load(classes_path.read_text(encoding="utf-8"))
    class_rows = config["classes"]
    class_names = [str(class_rows[index]) for index in range(int(config["num_classes"]))]
    return class_names, {name.casefold(): index for index, name in enumerate(class_names)}


def read_annotation_segments(
    annotation_path: Path,
    video_start: datetime,
    duration_sec: float,
    class_to_id: dict[str, int],
) -> tuple[list[AnnotationSegment], list[AnnotationSegment]]:
    """Return mapped segments and ignored-label/time segments, clipped to video."""
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing untrimmed annotation: {annotation_path}")

    mapped: list[AnnotationSegment] = []
    ignored: list[AnnotationSegment] = []
    with annotation_path.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("-", 2)
            if len(parts) != 3:
                raise ValueError(
                    f"{annotation_path}:{line_number}: malformed segment: {line!r}"
                )
            start_text, end_text, label = (part.strip() for part in parts)
            start = (parse_annotation_time(start_text) - video_start).total_seconds()
            end = (parse_annotation_time(end_text) - video_start).total_seconds()
            start = max(0.0, start)
            end = min(float(duration_sec), end)
            if end <= start:
                continue

            class_id = class_to_id.get(label.casefold())
            segment = AnnotationSegment(start, end, label, class_id)
            (mapped if class_id is not None else ignored).append(segment)
    return mapped, ignored


def parse_annotation_time(value: str) -> datetime:
    value = value.strip().strip("\x7f").strip()
    try:
        return datetime.strptime(value, "%Y/%m/%d %H:%M:%S.%f")
    except ValueError as error:
        raise ValueError(f"Unsupported annotation timestamp: {value!r}") from error


def read_sensor_csvs(
    sensor_dir: Path,
) -> tuple[np.ndarray, np.ndarray, datetime]:
    """Read timestamped three-axis CSV chunks, sort and deduplicate samples."""
    if not sensor_dir.is_dir():
        raise FileNotFoundError(f"Missing sensor directory: {sensor_dir}")

    timestamps: list[datetime] = []
    values: list[list[float]] = []
    for path in sorted(sensor_dir.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.reader(stream):
                if len(row) < 4:
                    continue
                try:
                    timestamp = parse_recording_time(row[0])
                    xyz = [float(value) for value in row[1:4]]
                except ValueError:
                    continue
                timestamps.append(timestamp)
                values.append(xyz)

    if not timestamps:
        raise ValueError(f"No valid three-axis sensor samples in {sensor_dir}")

    order = np.argsort(np.asarray(timestamps, dtype="datetime64[us]"))
    sorted_times = [timestamps[index] for index in order]
    sorted_values = np.asarray(values, dtype=np.float32)[order]

    unique_times: list[datetime] = []
    unique_values: list[np.ndarray] = []
    cursor = 0
    while cursor < len(sorted_times):
        next_cursor = cursor + 1
        while (next_cursor < len(sorted_times)
               and sorted_times[next_cursor] == sorted_times[cursor]):
            next_cursor += 1
        unique_times.append(sorted_times[cursor])
        unique_values.append(sorted_values[cursor:next_cursor].mean(axis=0))
        cursor = next_cursor

    seconds = np.asarray(
        [(timestamp - unique_times[0]).total_seconds()
         for timestamp in unique_times],
        dtype=np.float64,
    )
    return seconds, np.asarray(unique_values, dtype=np.float32), unique_times[0]


def align_sensor_to_video(
    sensor_times_sec: np.ndarray,
    signal: np.ndarray,
    sensor_origin: datetime,
    video_start: datetime,
    duration_sec: float,
    target_hz: float = 50.0,
    coverage_tolerance_sec: float = 0.5,
    allow_partial_coverage: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return resampled IMU, a validity mask, and alignment statistics."""
    if signal.ndim != 2 or signal.shape[1] != 3:
        raise ValueError(f"Expected IMU shape (T, 3), got {signal.shape}")
    if len(sensor_times_sec) != len(signal) or len(signal) < 2:
        raise ValueError("IMU timestamps and samples must have equal length >= 2")
    if target_hz <= 0 or duration_sec <= 0:
        raise ValueError("target_hz and duration_sec must be positive")

    relative_times = sensor_times_sec + (sensor_origin - video_start).total_seconds()
    start_coverage = float(relative_times[0])
    end_coverage = float(relative_times[-1])
    if not allow_partial_coverage and start_coverage > coverage_tolerance_sec:
        raise ValueError(
            f"IMU starts {start_coverage:.2f}s after video; "
            f"allowed {coverage_tolerance_sec:.2f}s"
        )
    if (
        not allow_partial_coverage
        and end_coverage < duration_sec - coverage_tolerance_sec
    ):
        raise ValueError(
            f"IMU ends {duration_sec - end_coverage:.2f}s before video end; "
            f"allowed {coverage_tolerance_sec:.2f}s"
        )

    n_samples = int(round(duration_sec * target_hz)) + 1
    grid = np.arange(n_samples, dtype=np.float64) / target_hz
    aligned = np.column_stack([
        np.interp(grid, relative_times, signal[:, channel])
        for channel in range(signal.shape[1])
    ]).astype(np.float32)
    source_gaps = np.diff(relative_times)
    typical_gap = float(np.median(source_gaps))
    max_valid_gap = max(3.0 * typical_gap, 2.0 / target_hz)
    right_indices = np.searchsorted(relative_times, grid, side="left")
    left_indices = np.clip(right_indices - 1, 0, len(relative_times) - 1)
    right_indices = np.clip(right_indices, 0, len(relative_times) - 1)
    exact_samples = np.isclose(
        relative_times[right_indices], grid, rtol=0.0, atol=1e-9
    )
    left_indices[exact_samples] = right_indices[exact_samples]
    bracket_gaps = relative_times[right_indices] - relative_times[left_indices]
    valid_mask = (
        (grid >= relative_times[0])
        & (grid <= relative_times[-1])
        & (bracket_gaps <= max_valid_gap)
    )
    max_gap = float(source_gaps.max())
    return aligned, valid_mask, {
        "sampling_rate_hz": target_hz,
        "samples": n_samples,
        "sensor_start_offset_sec": start_coverage,
        "sensor_end_offset_sec": end_coverage - duration_sec,
        "max_source_gap_sec": max_gap,
        "max_valid_source_gap_sec": max_valid_gap,
        "valid_samples": int(valid_mask.sum()),
        "valid_fraction": float(valid_mask.mean()),
    }
