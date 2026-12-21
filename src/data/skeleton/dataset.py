"""Manifest-driven skeleton dataset.

Stream (chọn bằng `stream`):
  joint(2) | joint_bone(4) | joint_bone_motion(6)      ← như cũ (baseline)
  rich(11) = joint(2)+bone(2)+motion(2)+bone_motion(2)+angle(cos,sin)(2)+conf(1)
  joint_bone_motion_3d(9) = XYZ joint + XYZ bone + XYZ motion

Dữ liệu NPY đã normalize bởi SkeletonProcessor — KHÔNG normalize lại ở đây.
"""
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd
import yaml

from src.data.skeleton.transforms import (
    train_transform, train_transform_3d, val_transform,
)
from src.data.skeleton.utd_mhad import UTD_PARENTS
from src.common.manifest_paths import resolve_train_val_manifests


COCO_PARENT = [-1, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 5, 6, 11, 12, 13, 14]

IN_CHANNELS = {"joint": 2, "joint_bone": 4, "joint_bone_motion": 6,
               "rich": 11, "joint_bone_motion_3d": 9}


def _parent_arrays(parent):
    idx = np.array([p if p >= 0 else 0 for p in parent])
    has = np.array([p >= 0 for p in parent])
    return idx, has


_COCO_P = _parent_arrays(COCO_PARENT)


def compute_bone(x: np.ndarray, parents=None) -> np.ndarray:
    """Compute joint-to-parent vectors; root joints have zero bone vectors."""
    idx, has = (_COCO_P if parents is None
                else _parent_arrays(parents))
    bone = x - x[:, idx]
    bone[:, ~has] = 0.0
    return bone


def compute_motion(x: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Vi phân thời gian; chia `step` để ra tốc độ trên frame gốc. motion[0] = motion[1]."""
    m = np.zeros_like(x)
    m[1:] = x[1:] - x[:-1]
    m[0] = m[1]
    return m / max(step, 1e-6)


def rich_features(kps: np.ndarray, step: float, speed_aware: bool = True) -> np.ndarray:
    """kps (T, 17, 3) → (T, 17, 11)."""
    s = step if speed_aware else 1.0
    joint = kps[:, :, :2]
    conf = kps[:, :, 2:3]
    bone = compute_bone(joint)
    motion = compute_motion(joint, s)
    bone_motion = compute_motion(bone, s)
    n = np.linalg.norm(bone, axis=-1, keepdims=True)
    ang = np.where(n > 1e-3, bone / np.maximum(n, 1e-6), 0.0)      # (cos, sin) của bone
    return np.concatenate([joint, bone, motion, bone_motion, ang, conf],
                          axis=-1).astype(np.float32)


def make_features(kps: np.ndarray, step: float, stream: str,
                  speed_aware: bool = True,
                  parents=None) -> np.ndarray:
    """Return skeleton features in (C, T, V) order."""
    if stream == "joint_bone_motion_3d":
        parents = UTD_PARENTS if parents is None else parents
        if len(parents) != kps.shape[1]:
            raise ValueError(
                f"Expected {kps.shape[1]} parents for the skeleton layout, "
                f"got {len(parents)}"
            )
        joint = kps[:, :, :3].astype(np.float32)
        bone = compute_bone(joint, parents)
        motion = compute_motion(joint, step if speed_aware else 1.0)
        feat = np.concatenate([joint, bone, motion], axis=-1)
        return np.ascontiguousarray(feat.transpose(2, 0, 1))

    if stream in ("joint", "joint_bone", "joint_bone_motion"):
        joint = kps[:, :, :2].astype(np.float32)
        parts = [joint]
        if "bone" in stream:
            parts.append(compute_bone(joint, parents))
        if "motion" in stream:
            parts.append(compute_motion(joint, step if speed_aware else 1.0))
        feat = np.concatenate(parts, axis=-1)                       # (T, 17, C)
        return np.ascontiguousarray(feat.transpose(2, 0, 1))

    g = rich_features(kps, step, speed_aware)                       # (T, 17, 11)
    g = g.transpose(2, 0, 1)                                        # (11, T, 17)
    if stream == "rich":
        return np.ascontiguousarray(g)
    raise ValueError(f"Unknown stream: {stream}")


class SkeletonDataset(Dataset):
    def __init__(self, manifest_path: str,
                 cfg_path: str = "configs/data/skeleton_mmact.yaml",
                 augment: bool = False,
                 stream: str = "joint_bone_motion",
                 aug_level: str = "light",
                 speed_aware_motion: bool = True,
                 cache: bool = True):
        if stream not in IN_CHANNELS:
            raise ValueError(f"Unknown stream: {stream}")
        with open(cfg_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        df = pd.read_csv(manifest_path)
        df = df[df["skeleton_path"].notna() & (df["skeleton_path"] != "")].copy()
        df["class_id"] = df["class_id"].astype(int)
        self.df = df.reset_index(drop=True)
        self.windowed = "window_sec" in self.df.columns

        self.paths = self.df["skeleton_path"].tolist()
        self.labels = self.df["class_id"].values.astype(np.int64)

        self.target_len = self.cfg["sequence"]["target_len"]
        self.num_joints = self.cfg["layout"]["num_joints"]
        self.parents = self.cfg["layout"].get("parents")
        self.spatial_mode = self.cfg["layout"].get("spatial_mode", "xy_conf")
        if self.spatial_mode not in {"xy_conf", "xyz"}:
            raise ValueError(f"Unsupported skeleton spatial mode: {self.spatial_mode}")
        if (self.spatial_mode == "xyz") != (stream == "joint_bone_motion_3d"):
            raise ValueError(
                f"Stream {stream!r} is incompatible with spatial mode "
                f"{self.spatial_mode!r}"
            )
        if self.parents is not None and len(self.parents) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} skeleton parents, got "
                f"{len(self.parents)}"
            )
        self.augment = augment
        self.stream = stream
        self.aug_level = aug_level
        self.speed_aware_motion = speed_aware_motion
        self.in_channels = IN_CHANNELS[stream]

        # Cache toàn bộ NPY vào RAM (nhỏ: vài trăm MB) → bỏ I/O mỗi lần __getitem__
        self._cache = None
        if cache and not self.windowed:
            self._cache = [self._load(p) for p in self.paths]

    @staticmethod
    def _load(path):
        kps = np.load(path)
        return np.nan_to_num(kps, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if self.windowed:
            row = self.df.iloc[idx]
            sequence = np.load(self.paths[idx], mmap_mode="r")
            duration = float(row["duration_sec"])
            start = float(row["start_sec"])
            end = float(row["end_sec"])
            if duration <= 0 or end <= start:
                raise ValueError(f"Invalid continuous skeleton window: {row['clip_id']}")
            start_idx = max(0, min(int(np.floor(start / duration * len(sequence))),
                                   len(sequence) - 1))
            end_idx = max(start_idx + 1, min(
                int(np.ceil(end / duration * len(sequence))), len(sequence)
            ))
            kps = np.nan_to_num(
                np.asarray(sequence[start_idx:end_idx]),
                nan=0.0, posinf=0.0, neginf=0.0,
            ).astype(np.float32, copy=False)
        else:
            kps = (
                self._cache[idx]
                if self._cache is not None else self._load(self.paths[idx])
            )

        if self.augment:
            if self.spatial_mode == "xyz":
                kps, step = train_transform_3d(
                    kps, self.target_len, self.aug_level)
            else:
                kps, step = train_transform(
                    kps, self.target_len, self.aug_level)
        else:
            kps, step = val_transform(kps, self.target_len)

        feat = make_features(
            kps, step, self.stream, self.speed_aware_motion, self.parents)
        return torch.from_numpy(feat).float(), int(self.labels[idx])


def build_loaders(manifest_dir: str | None, cfg_path: str,
                  batch_size: int, num_workers: int = 4,
                  stream: str = "joint_bone_motion",
                  aug_level: str = "light",
                  cache: bool = True,
                  protocol: str | None = None):
    from torch.utils.data import DataLoader, WeightedRandomSampler

    train_manifest, val_manifest = resolve_train_val_manifests(
        cfg_path, manifest_dir, protocol)
    train_ds = SkeletonDataset(str(train_manifest),
                               cfg_path, augment=True, stream=stream,
                               aug_level=aug_level, cache=cache)
    val_ds = SkeletonDataset(str(val_manifest),
                             cfg_path, augment=False, stream=stream, cache=cache)

    labels = train_ds.labels
    num_classes = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=num_classes)
    weight_per_class = 1.0 / np.clip(counts, 1, None)
    weights = weight_per_class[labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds),
                                    replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True,
                              persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)

    print(f"[Skeleton] stream={stream} aug={aug_level} "
          f"train={len(train_ds)} val={len(val_ds)} "
          f"| in_channels={train_ds.in_channels}")
    return train_loader, val_loader
