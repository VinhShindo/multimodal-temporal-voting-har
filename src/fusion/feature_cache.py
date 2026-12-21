"""Memory-mapped storage for frozen modality features used by fusion training."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


MODALITIES = ("rgb", "skeleton", "imu")
FEATURE_CACHE_FORMAT_VERSION = 1


def resolve_rgb_frame_cache(rgb_path: str, clip_id: str, split: str,
                            cache_root: Path) -> Path | None:
    normalized_path = rgb_path.replace("\\", "/")
    if "/cross_view_video/" in normalized_path:
        domain = "cross_view"
    elif "/cross_scene_video/" in normalized_path:
        domain = "cross_scene"
    else:
        return None
    candidates = (
        Path(cache_root) / domain / split / f"{clip_id}.npy",
        Path(cache_root) / domain / "train" / f"{clip_id}.npy",
        Path(cache_root) / domain / "val" / f"{clip_id}.npy",
    )
    return next((path for path in candidates if path.is_file()), None)


class CachedFeatureDataset(Dataset):
    def __init__(self, cache_dir: Path, signature: str,
                 clip_ids: list[str], labels: list[int]):
        self.cache_dir = Path(cache_dir)
        metadata_path = self.cache_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Feature cache metadata missing: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format_version") != FEATURE_CACHE_FORMAT_VERSION:
            raise ValueError(f"Unsupported feature cache format: {self.cache_dir}")
        if metadata.get("signature") != signature:
            raise ValueError(f"Feature cache signature mismatch: {self.cache_dir}")

        cached_ids = json.loads(
            (self.cache_dir / "clip_ids.json").read_text(encoding="utf-8")
        )
        self.clip_ids = list(clip_ids)
        if cached_ids != self.clip_ids:
            raise ValueError(f"Feature cache clip order mismatch: {self.cache_dir}")

        self.labels = np.load(self.cache_dir / "labels.npy", mmap_mode="r")
        expected_labels = np.asarray(labels, dtype=np.int64)
        if self.labels.shape != expected_labels.shape or not np.array_equal(
                self.labels, expected_labels):
            raise ValueError(f"Feature cache labels mismatch: {self.cache_dir}")

        self.features = {
            name: np.load(self.cache_dir / f"features_{name}.npy", mmap_mode="r")
            for name in MODALITIES
        }
        self.quality = {
            name: np.load(self.cache_dir / f"quality_{name}.npy", mmap_mode="r")
            for name in MODALITIES
        }
        self.boundaries = np.load(
            self.cache_dir / "boundary_targets.npy", mmap_mode="r"
        )
        self.token_labels = np.load(
            self.cache_dir / "token_labels.npy", mmap_mode="r"
        )

        count = len(self.clip_ids)
        if metadata.get("samples") != count:
            raise ValueError(f"Feature cache sample count mismatch: {self.cache_dir}")
        arrays = {
            **{f"features_{name}": self.features[name] for name in MODALITIES},
            **{f"quality_{name}": self.quality[name] for name in MODALITIES},
            "labels": self.labels,
            "boundary_targets": self.boundaries,
            "token_labels": self.token_labels,
        }
        for name, array in arrays.items():
            if array.shape[0] != count:
                raise ValueError(
                    f"Feature cache {name} has {array.shape[0]} rows; expected {count}"
                )
        if self.boundaries.shape != (count, 8, 2):
            raise ValueError("Cached boundary targets must have shape (N,8,2)")
        if self.token_labels.shape != (count, 8):
            raise ValueError("Cached token labels must have shape (N,8)")
        for modality in MODALITIES:
            if self.features[modality].ndim != 3:
                raise ValueError(
                    f"Cached {modality} features must have shape (N,T,D)"
                )
            if self.quality[modality].ndim != 3 or self.quality[modality].shape[2] != 2:
                raise ValueError(
                    f"Cached {modality} quality must have shape (N,T,2)"
                )
            expected_shape = metadata.get("feature_shapes", {}).get(modality)
            if expected_shape != list(self.features[modality].shape[1:]):
                raise ValueError(
                    f"Feature cache {modality} shape metadata mismatch: {self.cache_dir}"
                )

    def __len__(self) -> int:
        return len(self.clip_ids)

    def __getitem__(self, index: int):
        features = {
            name: torch.from_numpy(np.array(self.features[name][index], copy=True))
            for name in MODALITIES
        }
        quality = {
            name: torch.from_numpy(np.array(self.quality[name][index], copy=True))
            for name in MODALITIES
        }
        return (
            features,
            torch.tensor(int(self.labels[index]), dtype=torch.long),
            quality,
            torch.from_numpy(np.array(self.boundaries[index], copy=True)),
            torch.from_numpy(np.array(self.token_labels[index], copy=True)),
        )
