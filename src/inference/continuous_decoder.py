"""Decode overlapping window/token predictions onto the session timeline."""
from __future__ import annotations

import numpy as np

from src.inference.boundary import merge_nearby
from src.postprocess.smoothing import smooth_probs


def aggregate_to_frames(records: list[dict], duration: float, fps: float,
                        num_classes: int, smooth_kernel: int = 1):
    """Overlap-weight token probabilities onto the session frame timeline."""
    frame_count = max(0, int(round(duration * fps)))
    sums = np.zeros((frame_count, num_classes), dtype=np.float64)
    weights = np.zeros(frame_count, dtype=np.float64)
    for record in records:
        start, end = float(record["start"]), float(record["end"])
        token_probs = np.asarray(record["token_probs"], dtype=np.float64)
        if (end <= start or token_probs.ndim != 2
                or token_probs.shape[1] != num_classes
                or token_probs.shape[0] == 0):
            raise ValueError("Invalid token probabilities or window interval")
        token_width = (end - start) / token_probs.shape[0]
        for token_index, probs in enumerate(token_probs):
            token_start = start + token_index * token_width
            token_end = start + (token_index + 1) * token_width
            first = max(0, int(np.floor(token_start * fps)))
            last = min(frame_count, int(np.ceil(token_end * fps)))
            for frame in range(first, last):
                frame_start = frame / fps
                frame_end = min(duration, (frame + 1) / fps)
                overlap = max(
                    0.0, min(token_end, frame_end) - max(token_start, frame_start)
                )
                if overlap:
                    sums[frame] += overlap * probs
                    weights[frame] += overlap
    covered = weights > 0
    probs = np.zeros_like(sums, dtype=np.float32)
    probs[covered] = (sums[covered] / weights[covered, None]).astype(np.float32)
    if smooth_kernel > 1 and len(probs):
        probs = smooth_probs(probs, kernel=smooth_kernel)
    return probs, covered


def decode_token_boundary_scores(
    records: list[dict],
    threshold: float = 0.5,
    merge_gap_sec: float = 0.3,
) -> list[tuple[float, float]]:
    """Decode token start/end scores at their corresponding bin edges."""
    events = []
    for record in records:
        start, end = float(record["start"]), float(record["end"])
        token_probs = np.asarray(record["token_probs"])
        boundary_probs = np.asarray(record["boundary_probs"], dtype=np.float64)
        if (end <= start or token_probs.ndim != 2 or token_probs.shape[0] == 0
                or boundary_probs.shape != (token_probs.shape[0], 2)):
            raise ValueError("Invalid token or boundary probabilities for a window")
        token_width = (end - start) / token_probs.shape[0]
        for token_index, (start_score, end_score) in enumerate(boundary_probs):
            token_start = start + token_index * token_width
            token_end = start + (token_index + 1) * token_width
            events.append((token_start, float(start_score), None))
            events.append((token_end, None, float(end_score)))
    return decode_boundary_scores(
        events, threshold=threshold, merge_gap_sec=merge_gap_sec
    )


def decode_boundary_scores(events: list[tuple[float, float | None, float | None]],
                           threshold: float = 0.5,
                           merge_gap_sec: float = 0.3) -> list[tuple[float, float]]:
    """Pair token-start/token-end probabilities and merge nearby segments."""
    # Multiple overlapping windows can predict the same physical edge.
    # Pool their evidence by timestamp before applying the threshold.
    pooled: dict[float, list[list[float]]] = {}
    for time, start_score, end_score in events:
        key = round(float(time), 4)
        bucket = pooled.setdefault(key, [[], []])
        if start_score is not None:
            bucket[0].append(float(start_score))
        if end_score is not None:
            bucket[1].append(float(end_score))
    starts = sorted((t, float(np.mean(values[0])))
                    for t, values in pooled.items()
                    if values[0] and np.mean(values[0]) >= threshold)
    ends = sorted((t, float(np.mean(values[1])))
                  for t, values in pooled.items()
                  if values[1] and np.mean(values[1]) >= threshold)
    segments, end_cursor = [], 0
    for start, _ in starts:
        while end_cursor < len(ends) and ends[end_cursor][0] <= start:
            end_cursor += 1
        if end_cursor < len(ends):
            end = ends[end_cursor][0]
            segments.append((start, end))
            end_cursor += 1
    return merge_nearby(segments, max_gap_sec=merge_gap_sec)
