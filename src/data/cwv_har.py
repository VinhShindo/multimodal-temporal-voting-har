"""CWV-HAR split and timestamp helpers."""
from __future__ import annotations

import numpy as np


VALIDATION_SUBJECTS = frozenset({"subject_001", "subject_002"})
EXCLUDED_SESSIONS = frozenset({("subject_020", "session_03")})


def split_for_session(subject: str, session: str) -> str | None:
    if (subject, session) in EXCLUDED_SESSIONS:
        return None
    return "val" if subject in VALIDATION_SUBJECTS else "train"


def frame_bounds(
    timestamps_ms: np.ndarray, start_ms: int, end_ms: int
) -> tuple[int, int]:
    """Return a clamped, end-exclusive frame slice overlapping an interval."""
    timestamps = np.asarray(timestamps_ms, dtype=np.int64)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("Frame timestamps must be a non-empty 1D array")
    if np.any(np.diff(timestamps) < 0):
        raise ValueError("Frame timestamps must be sorted")
    if end_ms < start_ms:
        raise ValueError("Annotation end precedes its start")
    if end_ms < timestamps[0] or start_ms > timestamps[-1]:
        raise ValueError("Annotation does not overlap the recording")

    start = int(np.searchsorted(timestamps, start_ms, side="left"))
    end = int(np.searchsorted(timestamps, end_ms, side="right"))
    start = min(start, timestamps.size - 1)
    end = min(end, timestamps.size)
    if end <= start:
        nearest = int(np.argmin(np.abs(timestamps - start_ms)))
        return nearest, nearest + 1
    return start, end


def sample_frame_indices(start: int, end: int, count: int) -> np.ndarray:
    """Sample inclusive clip coverage from an end-exclusive frame slice."""
    if start < 0 or end <= start:
        raise ValueError(f"Invalid frame slice [{start}, {end})")
    if count <= 0:
        raise ValueError("Frame count must be positive")
    return np.rint(np.linspace(start, end - 1, count)).astype(np.int64)


def resample_imu_window(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    start_ms: int,
    end_ms: int,
    target_hz: float = 50.0,
) -> np.ndarray:
    """Interpolate XYZ IMU readings to a uniform grid inside an annotation."""
    timestamps = np.asarray(timestamps_ms, dtype=np.float64)
    signal = np.asarray(values, dtype=np.float32)
    if timestamps.ndim != 1 or signal.ndim != 2 or len(timestamps) != len(signal):
        raise ValueError("IMU timestamps and values must have matching lengths")
    if signal.shape[1] != 3:
        raise ValueError(f"Expected 3 IMU axes, got {signal.shape[1]}")
    if target_hz <= 0 or end_ms <= start_ms:
        raise ValueError("Invalid IMU target rate or annotation interval")

    valid = np.isfinite(timestamps) & np.isfinite(signal).all(axis=1)
    timestamps, signal = timestamps[valid], signal[valid]
    if timestamps.size < 2:
        raise ValueError("At least two valid IMU samples are required")
    order = np.argsort(timestamps, kind="stable")
    timestamps, signal = timestamps[order], signal[order]
    timestamps, unique_indices = np.unique(timestamps, return_index=True)
    signal = signal[unique_indices]

    clip_start = max(float(start_ms), float(timestamps[0]))
    clip_end = min(float(end_ms), float(timestamps[-1]))
    if clip_end <= clip_start:
        raise ValueError("IMU samples do not overlap the annotation")

    step_ms = 1000.0 / target_hz
    target = np.arange(clip_start, clip_end, step_ms, dtype=np.float64)
    if target.size == 0 or target[-1] < clip_end:
        target = np.append(target, clip_end)
    if target.size < 2:
        raise ValueError("Annotation contains fewer than two resampled IMU points")
    return np.stack(
        [np.interp(target, timestamps, signal[:, channel]) for channel in range(3)],
        axis=1,
    ).astype(np.float32)


def align_imu_recording(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    video_start_ms: int,
    num_frames: int,
    fps: float,
    target_hz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Align a timestamped IMU recording to the video's time-zero grid."""
    timestamps = np.asarray(timestamps_ms, dtype=np.float64)
    signal = np.asarray(values, dtype=np.float32)
    if timestamps.ndim != 1 or signal.ndim != 2 or len(timestamps) != len(signal):
        raise ValueError("IMU timestamps and values must have matching lengths")
    if signal.shape[1] != 3:
        raise ValueError(f"Expected 3 IMU axes, got {signal.shape[1]}")
    if num_frames <= 0 or fps <= 0 or target_hz <= 0:
        raise ValueError("Frame count, video FPS, and IMU rate must be positive")

    valid = np.isfinite(timestamps) & np.isfinite(signal).all(axis=1)
    timestamps, signal = timestamps[valid], signal[valid]
    if timestamps.size < 2:
        raise ValueError("At least two valid IMU samples are required")
    order = np.argsort(timestamps, kind="stable")
    timestamps, signal = timestamps[order], signal[order]
    timestamps, unique_indices = np.unique(timestamps, return_index=True)
    signal = signal[unique_indices]

    duration = num_frames / fps
    relative_times = (timestamps - float(video_start_ms)) / 1000.0
    if relative_times[0] > 0.5 or relative_times[-1] < duration - 0.5:
        raise ValueError(
            "IMU coverage differs from video by more than 0.5 seconds: "
            f"start={relative_times[0]:.3f}s, "
            f"end={relative_times[-1] - duration:.3f}s"
        )

    sample_count = int(round(duration * target_hz)) + 1
    grid = np.arange(sample_count, dtype=np.float64) / target_hz
    aligned = np.column_stack([
        np.interp(grid, relative_times, signal[:, channel])
        for channel in range(3)
    ]).astype(np.float32)

    source_gaps = np.diff(relative_times)
    typical_gap = float(np.median(source_gaps))
    max_valid_gap = max(3.0 * typical_gap, 2.0 / target_hz)
    right = np.searchsorted(relative_times, grid, side="left")
    left = np.clip(right - 1, 0, len(relative_times) - 1)
    right = np.clip(right, 0, len(relative_times) - 1)
    exact = np.isclose(relative_times[right], grid, rtol=0.0, atol=1e-9)
    left[exact] = right[exact]
    bracket_gaps = relative_times[right] - relative_times[left]
    valid_mask = (
        (grid >= relative_times[0])
        & (grid <= relative_times[-1])
        & (bracket_gaps <= max_valid_gap)
    )
    stats: dict[str, float | int] = {
        "sampling_rate_hz": target_hz,
        "sensor_start_offset_sec": float(relative_times[0]),
        "sensor_end_offset_sec": float(relative_times[-1] - duration),
        "valid_samples": int(valid_mask.sum()),
        "valid_fraction": float(valid_mask.mean()),
    }
    return aligned, valid_mask, stats
