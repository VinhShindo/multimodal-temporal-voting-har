"""Sliding-window RGB, skeleton and IMU inference for one session."""
from __future__ import annotations

import csv
import json
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.inference.sliding_window import generate_windows
from src.inference.predictor import ContinuousPredictor, fuse_probs
from src.inference.boundary import detect_boundaries, merge_nearby
from src.postprocess.smoothing import smooth_probs
from src.postprocess.pipeline import predictions_to_segments, run_postprocess

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINIMUM_IMU_VALID_FRACTION = 0.8


def has_existing_output_session(session_dir, output_root, active_log=None):
    session_name = Path(session_dir).name
    if output_root and (Path(output_root) / session_name).exists():
        return True
    if active_log is None:
        return False

    log_path = Path(active_log)
    if not log_path.is_file():
        raise FileNotFoundError(f"Active run log not found: {log_path}")
    for line in reversed(log_path.read_text(encoding="utf-8").splitlines()):
        if "→" in line:
            return False
        if "]" in line and line.split("]", 1)[1].strip() == session_name:
            return True
    return False


class LazyVideoReader:
    def __init__(self, video_path: Path):
        self.path = str(video_path)
        self.cap = None
        self._segments = None
        self._segment_starts = []
        self._current_segment = None
        if video_path.is_file():
            self.cap = cv2.VideoCapture(self.path)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
            self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        else:
            self._open_segmented_video(video_path.parent)
        self.endpoint_frame_fallbacks = 0
        if self.fps <= 0 or self.total <= 0:
            self.close()
            raise ValueError(f"Invalid video metadata: {video_path}")

    def _open_segmented_video(self, session_dir: Path) -> None:
        metadata_path = session_dir / "metadata.json"
        segments_path = session_dir / "segments.csv"
        if not metadata_path.is_file() or not segments_path.is_file():
            raise FileNotFoundError(
                f"Expected video.mp4 or a segments.csv playlist in {session_dir}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.fps = float(metadata["fps"])
        self.total = int(metadata["num_frames"])
        self._segments = []
        cursor = 0
        with segments_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                start = int(row["start_frame"])
                end = int(row["end_frame"])
                source_value = row.get("source_rgb_path", "")
                source_path = Path(source_value)
                if not source_path.is_absolute():
                    source_path = PROJECT_ROOT / source_path
                if start != cursor or end <= start or not source_path.is_file():
                    raise ValueError(
                        f"Invalid virtual video segment in {segments_path}: {row}"
                    )
                self._segments.append({
                    "start": start,
                    "end": end,
                    "source_num_frames": int(row["source_num_frames"]),
                    "source_path": source_path,
                })
                self._segment_starts.append(start)
                cursor = end
        if not self._segments or cursor != self.total:
            raise ValueError(
                f"Playlist frame count {cursor} does not match metadata {self.total}"
            )
        first_video = cv2.VideoCapture(str(self._segments[0]["source_path"]))
        if not first_video.isOpened():
            raise RuntimeError(
                f"Cannot open playlist source: {self._segments[0]['source_path']}"
            )
        self.width = int(first_video.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(first_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        first_video.release()

    def _read_frame(self, frame_index: int):
        if self._segments is None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            return self.cap.read()

        segment_index = bisect_right(self._segment_starts, frame_index) - 1
        if segment_index < 0:
            return False, None
        segment = self._segments[segment_index]
        if frame_index >= segment["end"]:
            return False, None
        if self._current_segment != segment_index:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(str(segment["source_path"]))
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open playlist source: {segment['source_path']}")
            self._current_segment = segment_index
        local_index = frame_index - segment["start"]
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, local_index)
        ok, frame = self.cap.read()
        if ok and (frame.shape[1], frame.shape[0]) != (self.width, self.height):
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return ok, frame

    def read_sampled_range(
        self, start_idx: int, end_idx: int, num_samples: int
    ) -> np.ndarray | None:
        start_idx = max(0, start_idx)
        end_idx = min(self.total, end_idx)
        if end_idx <= start_idx:
            return np.zeros((0, self.height, self.width, 3), dtype=np.uint8)
        frames = []
        indices = np.linspace(
            0, end_idx - start_idx - 1, num_samples
        ).astype(np.int64)
        for index in indices:
            frame_index = start_idx + int(index)
            ok, frame = self._read_frame(frame_index)
            if not ok:
                if frame_index == self.total - 1 and self.total > 1:
                    ok, frame = self._read_frame(self.total - 2)
                    if ok:
                        self.endpoint_frame_fallbacks += 1
                if ok:
                    frames.append(frame)
                    continue
                return None
            frames.append(frame)
        return np.stack(frames, axis=0)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._current_segment = None


def run_continuous(
    session_dir,
    predictor: ContinuousPredictor,
    class_names,
    window_sec=5.0,
    step_sec=0.5,
    fps=30.0,
    imu_hz=50.0,
    fusion_weights=None,
    use_boundary=True,
    smooth_kernel=3,
    t_avg=2.0,
    min_duration=1.0,
    conf_threshold=0.0,
    boundary_refine_tolerance=0.0,
    log_fn=None,
    batch_size=1,
):
    def log(message):
        (log_fn or print)(message)

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("Inference batch size must be a positive integer")

    session_dir = Path(session_dir)
    metadata_path = session_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing session metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    fps = float(metadata.get("fps", fps))
    imu_hz = float(
        metadata.get("imu_stats", {}).get("sampling_rate_hz", imu_hz)
    )
    duration = float(metadata["duration_sec"])
    if fps <= 0 or imu_hz <= 0 or duration <= 0:
        raise ValueError(f"Invalid timing metadata in {metadata_path}")

    normalized_skeleton_path = session_dir / "skeleton.npy"
    raw_skeleton_path = session_dir / "skeleton_raw.npy"
    normalized_skeleton = (
        np.load(normalized_skeleton_path)
        if normalized_skeleton_path.is_file() else None
    )
    raw_skeleton = (
        np.load(raw_skeleton_path) if raw_skeleton_path.is_file() else None
    )
    if normalized_skeleton is None and raw_skeleton is None:
        skeleton = None
    else:
        skeleton = (
            normalized_skeleton if normalized_skeleton is not None else raw_skeleton
        )
    has_raw_skeleton = raw_skeleton is not None
    skeleton_for_inference = raw_skeleton if has_raw_skeleton else skeleton
    skeleton_entry = predictor.models.get("skeleton", {})
    skeleton_num_joints = int(skeleton_entry.get("num_joints", 17))
    skeleton_has_confidence = bool(
        skeleton_entry.get("has_confidence", True)
    )
    imu_entry = predictor.models.get("imu", {})
    imu_channels = int(imu_entry.get("in_channels", 3))
    if (
        normalized_skeleton is not None
        and raw_skeleton is not None
        and normalized_skeleton.shape != raw_skeleton.shape
    ):
        raise ValueError(
            f"Raw and normalized skeleton shapes differ: "
            f"{raw_skeleton.shape} vs {normalized_skeleton.shape}"
        )
    if skeleton is not None and (
        skeleton.ndim != 3
        or skeleton.shape[1:] != (skeleton_num_joints, 3)
    ):
        raise ValueError(
            f"Expected skeleton shape (T, {skeleton_num_joints}, 3), "
            f"got {skeleton.shape}"
        )
    imu_path = session_dir / "imu.npy"
    imu = np.load(imu_path) if imu_path.is_file() else None
    imu_valid_mask_path = session_dir / "imu_valid_mask.npy"
    imu_valid_mask = (
        np.load(imu_valid_mask_path).astype(bool, copy=False)
        if imu_valid_mask_path.is_file() and imu is not None
        else None
    )
    if imu is not None and (imu.ndim != 2 or imu.shape[1] != imu_channels):
        raise ValueError(
            f"Expected raw IMU shape (T, {imu_channels}), got {imu.shape}"
        )
    if imu_valid_mask is not None and imu_valid_mask.shape != (len(imu),):
        raise ValueError(
            f"IMU validity mask shape {imu_valid_mask.shape} does not match "
            f"IMU samples {(len(imu),)}"
        )
    if skeleton is None:
        log(
            "  Skeleton unavailable (skeleton.npy and skeleton_raw.npy missing); "
            "using remaining modalities"
        )
    if imu is None:
        log(f"  IMU unavailable ({imu_path} missing); using remaining modalities")

    windows = generate_windows(duration, window_sec, step_sec)
    log(
        f"  Duration: {duration:.1f}s (fps={fps:g}, imu_hz={imu_hz:g}; "
        f"skeleton={None if skeleton is None else skeleton.shape}, "
        f"imu={None if imu is None else imu.shape})"
    )
    log(f"  Windows: {len(windows)}")

    video_path = session_dir / "video.mp4"
    segments_path = session_dir / "segments.csv"
    video_reader = (
        LazyVideoReader(video_path)
        if video_path.is_file() or segments_path.is_file()
        else None
    )
    if video_reader is None:
        log(
            "  RGB unavailable (video.mp4 and segments.csv missing); "
            "using remaining modalities"
        )
    else:
        log(
            f"  Video: {video_reader.width}x{video_reader.height} @ "
            f"{video_reader.fps:.2f}fps, {video_reader.total} frames"
        )
        if abs(video_reader.fps - fps) > 0.1:
            video_reader.close()
            raise ValueError(
                f"Metadata fps {fps:g} does not match video fps "
                f"{video_reader.fps:g} in {session_dir}"
            )

    window_records = []
    missing_modality_windows = {"skeleton": 0, "imu": 0, "rgb": 0}
    try:
        batch_starts = range(0, len(windows), batch_size)
        for batch_start in tqdm(
            batch_starts,
            total=(len(windows) + batch_size - 1) // batch_size,
            desc="  pred batches",
            disable=log_fn is None,
        ):
            window_batch = windows[batch_start:batch_start + batch_size]
            skeleton_batch = []
            imu_batch = []
            rgb_batch = []
            for window in window_batch:
                skeleton_window = None
                if skeleton_for_inference is not None:
                    s0 = max(
                        0,
                        min(
                            round(window.start * fps),
                            skeleton_for_inference.shape[0] - 1,
                        ),
                    )
                    s1 = max(
                        s0 + 1,
                        min(
                            round(window.end * fps),
                            skeleton_for_inference.shape[0],
                        ),
                    )
                    candidate_skeleton = skeleton_for_inference[s0:s1]
                    if (
                        len(candidate_skeleton) >= 5
                        and np.isfinite(candidate_skeleton).all()
                        and (
                            not skeleton_has_confidence
                            or np.any(candidate_skeleton[:, :, 2] >= 0.1)
                        )
                    ):
                        skeleton_window = candidate_skeleton
                skeleton_batch.append(skeleton_window)

                imu_window = None
                if imu is not None:
                    i0 = max(
                        0, min(round(window.start * imu_hz), imu.shape[0] - 1)
                    )
                    i1 = max(
                        i0 + 1, min(round(window.end * imu_hz), imu.shape[0])
                    )
                    candidate_imu = imu[i0:i1]
                    valid_imu = np.isfinite(candidate_imu).all()
                    if imu_valid_mask is not None:
                        valid_imu = valid_imu and bool(
                            imu_valid_mask[i0:i1].mean()
                            >= MINIMUM_IMU_VALID_FRACTION
                        )
                    if valid_imu:
                        imu_window = candidate_imu
                imu_batch.append(imu_window)

                rgb_window = None
                if video_reader is not None:
                    f0 = max(
                        0,
                        min(
                            round(window.start * video_reader.fps),
                            video_reader.total - 1,
                        ),
                    )
                    f1 = max(
                        f0 + 1,
                        min(
                            round(window.end * video_reader.fps),
                            video_reader.total,
                        ),
                    )
                    rgb_window = video_reader.read_sampled_range(
                        f0,
                        f1,
                        predictor.models["rgb"]["num_frames"],
                    )
                rgb_batch.append(rgb_window)

            batch_probabilities = {
                "skeleton": predictor.predict_skeleton_batch(
                    skeleton_batch, already_normalized=not has_raw_skeleton
                ),
                "imu": predictor.predict_imu_batch(imu_batch),
                "rgb": predictor.predict_rgb_batch(rgb_batch),
            }
            for modality, values in batch_probabilities.items():
                if len(values) != len(window_batch):
                    raise RuntimeError(
                        f"{modality} predictor returned {len(values)} results for "
                        f"a batch of {len(window_batch)} windows"
                    )
                missing_modality_windows[modality] += sum(
                    value is None for value in values
                )

            for index, window in enumerate(window_batch):
                probabilities = {
                    modality: values[index]
                    for modality, values in batch_probabilities.items()
                }
                fused = fuse_probs(probabilities, fusion_weights)
                if fused is None:
                    raise RuntimeError(
                        f"No modality produced a prediction for window "
                        f"{window.window_id} in {session_dir}"
                    )
                window_records.append({
                    "window_id": window.window_id,
                    "start": window.start,
                    "end": window.end,
                    "probs": fused,
                })
    finally:
        if video_reader is not None:
            video_reader.close()

    if video_reader is not None and video_reader.endpoint_frame_fallbacks:
        log(
            "  Video endpoint fallback: repeated the preceding decodable frame "
            f"{video_reader.endpoint_frame_fallbacks} time(s)"
        )
    for modality, missing_count in missing_modality_windows.items():
        if missing_count:
            log(
                f"  {modality.capitalize()} omitted from "
                f"{missing_count}/{len(windows)} windows; fusion renormalized "
                "over available modalities"
            )

    if not window_records:
        raise RuntimeError(f"No inference windows produced for {session_dir}")

    window_probs_raw = np.stack([record["probs"] for record in window_records])
    probs_all = window_probs_raw.copy()
    if smooth_kernel > 1:
        probs_all = smooth_probs(probs_all, kernel=smooth_kernel)

    predictions = []
    for index, record in enumerate(window_records):
        class_id = int(probs_all[index].argmax())
        predictions.append({
            "window_id": record["window_id"],
            "start": record["start"],
            "end": record["end"],
            "class_id": class_id,
            "confidence": float(probs_all[index, class_id]),
        })

    raw_segments = predictions_to_segments(predictions, class_names)
    boundaries = []
    if use_boundary and skeleton is not None and skeleton_has_confidence:
        boundaries = merge_nearby(
            detect_boundaries(skeleton, fps=fps, percentile=75.0),
            max_gap_sec=0.3,
        )

    gap_mask = None
    if skeleton is not None and skeleton_has_confidence:
        skeleton_for_gaps = raw_skeleton if raw_skeleton is not None else skeleton
        has_pose = np.any(
            np.isfinite(skeleton_for_gaps[:, :, 2])
            & (skeleton_for_gaps[:, :, 2] >= 0.1),
            axis=1,
        )
        gap_mask = ~has_pose
    final_segments = run_postprocess(
        predictions,
        class_names,
        duration=duration,
        fps=fps,
        num_classes=len(class_names),
        gap_mask=gap_mask,
        smooth_kernel=0,
        t_avg=t_avg,
        min_duration=min_duration,
        conf_threshold=conf_threshold,
        boundary_intervals=boundaries,
        boundary_tolerance_sec=boundary_refine_tolerance,
        use_refinement=True,
    )
    return {
        "windows": predictions,
        "window_probs": probs_all,
        "window_probs_raw": window_probs_raw,
        "boundaries": boundaries,
        "segments_raw": raw_segments,
        "segments_final": final_segments,
        "duration": duration,
        "metadata": metadata,
        "gap_mask": gap_mask,
        "video_endpoint_fallbacks": (
            video_reader.endpoint_frame_fallbacks if video_reader is not None else 0
        ),
        "missing_modality_windows": missing_modality_windows,
        "missing_imu_windows": missing_modality_windows["imu"],
        "boundary_refine_tolerance": boundary_refine_tolerance,
    }
