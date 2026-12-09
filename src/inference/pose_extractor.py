"""Extract raw COCO-17 person keypoints from untrimmed RGB recordings."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import monotonic

import numpy as np
import torch


class KeypointRCNNPoseExtractor:
    def __init__(
        self,
        device: str = "cuda",
        score_threshold: float = 0.5,
        batch_size: int = 1,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested pose device {device!r}, but CUDA is unavailable"
            )

        from torchvision.models.detection import (
            KeypointRCNN_ResNet50_FPN_Weights,
            keypointrcnn_resnet50_fpn,
        )

        self.device = torch.device(device)
        self.score_threshold = score_threshold
        self.batch_size = batch_size
        self.model = keypointrcnn_resnet50_fpn(
            weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def extract(
        self,
        video_path: Path,
        progress_fn: Callable[[int, int, float], None] | None = None,
    ) -> tuple[np.ndarray, dict]:
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError(
                "OpenCV is required to extract poses from untrimmed video"
            ) from error

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0 or fps <= 0:
            capture.release()
            raise ValueError(
                f"Invalid video metadata for {video_path}: "
                f"frames={frame_count}, fps={fps}"
            )

        all_keypoints = np.zeros((frame_count, 17, 3), dtype=np.float32)
        frame_offset = 0
        frame_batch: list[np.ndarray] = []
        started = monotonic()
        next_progress = 300

        def infer_batch(frames: list[np.ndarray], offset: int) -> None:
            nonlocal all_keypoints, next_progress
            if not frames:
                return
            required_frames = offset + len(frames)
            if required_frames > len(all_keypoints):
                expanded = np.zeros(
                    (required_frames, 17, 3), dtype=np.float32
                )
                expanded[:len(all_keypoints)] = all_keypoints
                all_keypoints = expanded
            tensors = [
                torch.from_numpy(frame).permute(2, 0, 1).float().div_(255.0)
                for frame in frames
            ]
            detections = self.model([frame.to(self.device) for frame in tensors])
            for batch_index, result in enumerate(detections):
                scores = result["scores"]
                eligible = torch.nonzero(
                    scores >= self.score_threshold, as_tuple=False
                ).flatten()
                if eligible.numel() == 0:
                    continue
                person_index = int(scores[eligible].argmax().item())
                person_index = int(eligible[person_index].item())
                points = result["keypoints"][person_index].detach().cpu().numpy()
                point_scores = result["keypoints_scores"][person_index].detach().cpu().numpy()
                all_keypoints[offset + batch_index, :, :2] = points[:, :2]
                all_keypoints[offset + batch_index, :, 2] = point_scores
            completed = offset + len(frames)
            if progress_fn and (
                completed >= next_progress or completed >= frame_count
            ):
                progress_fn(completed, frame_count, monotonic() - started)
                next_progress = ((completed // 300) + 1) * 300

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_batch.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(frame_batch) == self.batch_size:
                infer_batch(frame_batch, frame_offset)
                frame_offset += len(frame_batch)
                frame_batch.clear()
        capture.release()

        if frame_batch:
            infer_batch(frame_batch, frame_offset)
            frame_offset += len(frame_batch)
        if frame_offset != frame_count:
            all_keypoints = all_keypoints[:frame_offset]

        detected_frames = int(np.any(all_keypoints[:, :, 2] > 0, axis=1).sum())
        return all_keypoints, {
            "frames": int(len(all_keypoints)),
            "fps": fps,
            "detected_frames": detected_frames,
            "detection_rate": (
                float(detected_frames / len(all_keypoints))
                if len(all_keypoints) else 0.0
            ),
        }
