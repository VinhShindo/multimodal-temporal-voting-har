"""Train feature-level FTMT fusion while keeping modality benchmarks fixed.

Example:
  python scripts/09_train_feature_fusion.py --protocol x_view \
    --rgb-run outputs/runs/rgb/<run> --skeleton-run outputs/runs/skeleton/<run> \
    --imu-run outputs/runs/imu/<run>
"""
import argparse
import hashlib
import inspect
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = Path(__file__).resolve().parent.parent

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset

from src.common.run_logger import RunLogger, load_class_names
from src.data.rgb.dataset import RGBDataset
from src.data.skeleton.dataset import SkeletonDataset
from src.data.imu.dataset import IMUDataset, compute_stats
from src.models.rgb.video_backbone import build_video_model
from src.models.skeleton.ctrgcn import build_model as build_skeleton_model
from src.models.imu.architectures import build_imu_model
from src.fusion.hierarchical import ReliabilityAwareHierarchicalFusion, FUSION_VARIANTS
from src.fusion.feature_cache import (
    CachedFeatureDataset,
    FEATURE_CACHE_FORMAT_VERSION,
    MODALITIES,
    resolve_rgb_frame_cache,
)
from src.fusion.quality import modality_quality_from_inputs
from torch.nn import functional as F


class AlignedFeatureDataset(Dataset):
    """Join existing modality datasets by clip_id, preserving label agreement."""

    def __init__(self, manifest: Path, rgb_cfg: str, sk_cfg: str, imu_cfg: str,
                 stream: str, feature_set: str, imu_stats: dict,
                 boundary_targets: str | None = None,
                 token_targets: str | None = None):
        self.rgb = RGBDataset(str(manifest), rgb_cfg, augment=False,
                              cache_in_memory=False, cache_max_clips=0)
        rgb_cache_count = 0
        rgb_cache_root = ROOT / "data" / "processed" / "MMAct" / "rgb"
        for index, row in self.rgb.df.iterrows():
            if Path(self.rgb.paths[index]).suffix.lower() == ".npy":
                rgb_cache_count += 1
                continue
            clip_id = str(row["clip_id"])
            cached_path = resolve_rgb_frame_cache(
                str(row.get("rgb_path", "")), clip_id, manifest.stem, rgb_cache_root
            )
            if cached_path is not None:
                self.rgb.paths[index] = str(cached_path)
                rgb_cache_count += 1
        self.rgb.cache_max_clips = 4
        print(
            f"[RGB frame cache] Using {rgb_cache_count}/{len(self.rgb)} cached clips; "
            f"uncached clips will be decoded once while building feature cache.",
            flush=True,
        )
        self.skeleton = SkeletonDataset(str(manifest), sk_cfg, augment=False,
                                        stream=stream, cache=False)
        self.imu = IMUDataset(str(manifest), imu_cfg, stats=imu_stats,
                              training=False, feature_set=feature_set)
        self.maps = []
        for dataset in (self.rgb, self.skeleton, self.imu):
            df = dataset.df
            if "clip_id" not in df:
                raise ValueError(f"{type(dataset).__name__} manifest has no clip_id")
            mapping = dict(zip(df.clip_id.astype(str), range(len(df))))
            self.maps.append(mapping)
        common = set.intersection(*(set(x) for x in self.maps))
        self.clip_ids = sorted(common)
        if not self.clip_ids:
            raise ValueError(f"No aligned RGB/skeleton/IMU clips in {manifest}")
        labels = {}
        for dataset, mapping in zip((self.rgb, self.skeleton, self.imu), self.maps):
            for cid in self.clip_ids:
                label = int(dataset.df.iloc[mapping[cid]]["class_id"])
                if cid in labels and labels[cid] != label:
                    raise ValueError(f"Label mismatch for aligned clip {cid}")
                labels[cid] = label
        self.labels = [labels[cid] for cid in self.clip_ids]
        self.token_map = {}
        if token_targets:
            token_df = pd.read_csv(token_targets)
            required = {"clip_id", "token_idx", "class_id"}
            if not required.issubset(token_df.columns):
                raise ValueError(f"Token labels CSV requires columns {sorted(required)}")
            for cid, rows in token_df.groupby(token_df["clip_id"].astype(str)):
                targets = np.full(8, -100, dtype=np.int64)
                seen = set()
                for _, row in rows.iterrows():
                    token = int(row["token_idx"])
                    label = int(row["class_id"])
                    if (token < 0 or token >= 8 or token in seen
                            or label < -100):
                        raise ValueError(f"Invalid/duplicate token target for {cid}")
                    targets[token] = label
                    seen.add(token)
                if len(seen) != 8:
                    raise ValueError(f"Token targets for {cid} must cover all 8 tokens")
                self.token_map[cid] = targets
            missing = set(self.clip_ids) - set(self.token_map)
            if missing:
                raise ValueError(f"Token targets missing {len(missing)} aligned clips")
        else:
            token_columns = [f"token_{index}" for index in range(8)]
            if set(token_columns).issubset(self.rgb.df.columns):
                for _, row in self.rgb.df.iterrows():
                    cid = str(row["clip_id"])
                    targets = np.asarray(
                        [int(row[column]) for column in token_columns],
                        dtype=np.int64,
                    )
                    if np.any(targets < -100):
                        raise ValueError(f"Invalid token target for {cid}")
                    self.token_map[cid] = targets
        self.boundary_map = {}
        if boundary_targets:
            boundary_df = pd.read_csv(boundary_targets)
            required = {"clip_id", "token_idx", "start", "end"}
            if not required.issubset(boundary_df.columns):
                raise ValueError(f"Boundary CSV requires columns {sorted(required)}")
            for cid, rows in boundary_df.groupby(boundary_df["clip_id"].astype(str)):
                values = np.zeros((8, 2), dtype=np.float32)
                seen = set()
                for _, row in rows.iterrows():
                    token = int(row["token_idx"])
                    if token < 0 or token >= 8:
                        raise ValueError(f"Invalid boundary token {token} for {cid}")
                    if token in seen:
                        raise ValueError(f"Duplicate boundary token {token} for {cid}")
                    target = np.asarray([row["start"], row["end"]], dtype=np.float32)
                    if not np.isfinite(target).all() or not np.isin(target, [0.0, 1.0]).all():
                        raise ValueError(
                            f"Boundary targets for {cid} token {token} must be binary"
                        )
                    values[token] = target
                    seen.add(token)
                if len(seen) != 8:
                    raise ValueError(f"Boundary targets for {cid} must cover all 8 tokens")
                self.boundary_map[cid] = values
            missing = set(self.clip_ids) - set(self.boundary_map)
            if missing:
                raise ValueError(f"Boundary targets missing {len(missing)} aligned clips")
        else:
            boundary_columns = [
                f"boundary_{index}_{edge}"
                for index in range(8)
                for edge in ("start", "end")
            ]
            if set(boundary_columns).issubset(self.rgb.df.columns):
                for _, row in self.rgb.df.iterrows():
                    cid = str(row["clip_id"])
                    if cid not in common:
                        continue
                    values = np.asarray(
                        [[row[f"boundary_{index}_{edge}"] for edge in ("start", "end")]
                         for index in range(8)],
                        dtype=np.float32,
                    )
                    if (not np.isfinite(values).all()
                            or not np.isin(values, [0.0, 1.0]).all()):
                        raise ValueError(f"Invalid boundary targets for {cid}")
                    self.boundary_map[cid] = values

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, index):
        cid = self.clip_ids[index]
        ri, si, ii = (mapping[cid] for mapping in self.maps)
        rgb, yr = self.rgb[ri]
        skeleton, ys = self.skeleton[si]
        imu, yi = self.imu[ii]
        if len({int(yr), int(ys), int(yi)}) != 1:
            raise ValueError(f"Label mismatch for clip {cid}")
        # deterministic evaluation yields (crop, C, T); use the center crop
        if imu.ndim == 3:
            imu = imu[imu.shape[0] // 2]
        boundary = self.boundary_map.get(cid, np.zeros((8, 2), dtype=np.float32))
        token_labels = self.token_map.get(cid, np.full(8, -100, dtype=np.int64))
        return (rgb, skeleton, imu, int(yr), cid, torch.from_numpy(boundary),
                torch.from_numpy(token_labels))


def _load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def _load_backbones(args, device, imu_stats):
    specs = {}
    # RGB
    rgb_cfg = _load_yaml(Path(args.rgb_run) / "config.yaml")
    rc = rgb_cfg.get("model", {})
    rgb_arch = rc.get("arch", "mc3_18")
    rgb_classes = int(rc.get("num_classes", 35))
    rgb = build_video_model(rgb_arch, rgb_classes, pretrained=False,
                            dropout=float(rc.get("dropout", 0.3)))
    rgb_ckpt = torch.load(Path(args.rgb_run) / "best.pt", map_location="cpu", weights_only=False)
    rgb.load_state_dict(rgb_ckpt["model_state"])
    specs["rgb"] = (rgb.to(device).eval(), rgb_classes)

    # Skeleton
    sk_cfg = _load_yaml(Path(args.skeleton_run) / "config.yaml")
    sc = sk_cfg.get("model", {})
    sk_ckpt = torch.load(Path(args.skeleton_run) / "best.pt", map_location="cpu", weights_only=False)
    sk_arch = sk_ckpt.get("arch", sc.get("arch", "ctrgcn_head"))
    stream = sk_ckpt.get("stream", args.skeleton_stream or "rich")
    sk_channels = int(sk_ckpt.get("in_channels", 11 if stream == "rich" else 6))
    sk_num_joints = int(sc.get("num_joints", 17))
    sk_target_len = int(sk_ckpt.get("target_len", sc.get("target_len", 64)))
    sk_classes = int(sc.get("num_classes", 35))
    skeleton = build_skeleton_model(sk_arch, sk_classes, sk_num_joints, sk_channels,
                                    target_len=sk_target_len,
                                    dropout=float(sc.get("dropout", 0.4)),
                                    tf_depth=int(sc.get("tf_depth", 2)),
                                    tf_heads=int(sc.get("tf_heads", 4)),
                                    drop_path=float(sc.get("drop_path", 0.1)),
                                    part_drop=float(sc.get("part_drop", 0.1)),
                                    graph_edges=sc.get("graph_edges"),
                                    graph_center=sc.get("graph_center"),
                                    parts=sc.get("parts"))
    skeleton.load_state_dict(sk_ckpt["model_state"])
    specs["skeleton"] = (skeleton.to(device).eval(), sk_classes)

    # IMU
    imu_cfg = _load_yaml(Path(args.imu_run) / "config.yaml")
    ic = imu_cfg.get("model", {})
    arch = ic.get("arch", ic.get("name", "tcn"))
    in_channels = int(ic.get("in_channels", 10))
    imu_classes = int(ic.get("num_classes", 35))
    imu_model = build_imu_model(arch, in_channels, imu_classes,
                                float(ic.get("dropout", 0.25)))
    imu_ckpt = torch.load(Path(args.imu_run) / "best.pt", map_location="cpu", weights_only=False)
    imu_model.load_state_dict(imu_ckpt.get("model_state", imu_ckpt))
    specs["imu"] = (imu_model.to(device).eval(), imu_classes)
    if len({rgb_classes, sk_classes, imu_classes}) != 1:
        raise ValueError("Selected modality checkpoints have different class counts")
    for model, _ in specs.values():
        model.requires_grad_(bool(args.fine_tune_backbones))
    return specs, {"rgb": 512, "skeleton": 256, "imu": 64}, stream


def extract_feature_batch(batch, backbones, device):
    rgb, skeleton, imu, labels, _clip_ids, boundary, token_labels = batch
    rgb_model = backbones["rgb"][0]
    sk_model = backbones["skeleton"][0]
    imu_model = backbones["imu"][0]
    rgb = rgb.to(device)
    skeleton = skeleton.to(device)
    imu = imu.to(device)
    if not hasattr(rgb_model.model, "extract_features"):
        raise TypeError("Selected RGB backbone has no temporal extract_features()")
    if not hasattr(sk_model, "extract_features"):
        raise TypeError("Selected skeleton backbone has no temporal extract_features()")
    if not hasattr(imu_model, "extract_features"):
        raise TypeError("Selected IMU backbone has no temporal extract_features()")
    features = {
        "rgb": rgb_model.model.extract_features(rgb),
        "skeleton": sk_model.extract_features(skeleton),
        "imu": imu_model.extract_features(imu),
    }
    features = {
        name: F.adaptive_avg_pool1d(value.transpose(1, 2), 8).transpose(1, 2)
        for name, value in features.items()
    }
    quality = modality_quality_from_inputs(rgb, skeleton, imu)
    quality = {
        name: F.adaptive_avg_pool1d(value.transpose(1, 2), 8).transpose(1, 2).to(device)
        for name, value in quality.items()
    }
    return (features, labels.to(device), quality, boundary.to(device),
            token_labels.to(device))


def _file_identity(path: str | Path) -> dict:
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_cache_signature(args, train_manifest: Path,
                             val_manifest: Path, feature_set: str,
                             stream: str, train_dataset: AlignedFeatureDataset,
                             val_dataset: AlignedFeatureDataset,
                             imu_stats: dict) -> str:
    config_paths = (
        args.rgb_data_cfg, args.skeleton_data_cfg, args.imu_data_cfg,
        args.classes_cfg,
    )
    run_paths = (args.rgb_run, args.skeleton_run, args.imu_run)
    pipeline_paths = (
        ROOT / "src" / "data" / "rgb" / "dataset.py",
        ROOT / "src" / "data" / "skeleton" / "dataset.py",
        ROOT / "src" / "data" / "imu" / "dataset.py",
        ROOT / "src" / "data" / "continuous_windows.py",
        ROOT / "src" / "models" / "rgb" / "video_backbone.py",
        ROOT / "src" / "models" / "skeleton" / "ctrgcn.py",
        ROOT / "src" / "models" / "imu" / "architectures.py",
        ROOT / "src" / "fusion" / "quality.py",
    )
    payload = {
        "format_version": FEATURE_CACHE_FORMAT_VERSION,
        "protocol": args.protocol,
        "feature_set": feature_set,
        "skeleton_stream": stream,
        "imu_normalization": {
            "mu": np.asarray(imu_stats["mu"]).tolist(),
            "std": np.asarray(imu_stats["std"]).tolist(),
        },
        "rgb_cached_clip_ids": {
            "train": [
                clip_id for clip_id in train_dataset.clip_ids
                if Path(train_dataset.rgb.paths[
                    train_dataset.maps[0][clip_id]
                ]).suffix.lower() == ".npy"
            ],
            "val": [
                clip_id for clip_id in val_dataset.clip_ids
                if Path(val_dataset.rgb.paths[
                    val_dataset.maps[0][clip_id]
                ]).suffix.lower() == ".npy"
            ],
        },
        "manifests": {
            str(path.resolve()): _file_identity(path)
            for path in (train_manifest, val_manifest)
        },
        "configs": {
            str(Path(path).resolve()): _file_digest(path)
            for path in config_paths
        },
        "feature_pipeline": {
            str(path.resolve()): _file_digest(path) for path in pipeline_paths
        },
        "feature_extraction_code": {
            name: hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
            for name, function in (
                ("aligned_dataset", AlignedFeatureDataset),
                ("load_backbones", _load_backbones),
                ("extract_features", extract_feature_batch),
            )
        },
        "backbones": {
            modality: {
                "config": _file_digest(Path(run_dir) / "config.yaml"),
                "checkpoint": _file_identity(Path(run_dir) / "best.pt"),
            }
            for modality, run_dir in zip(MODALITIES, run_paths)
        },
        "targets": {
            key: _file_identity(value)
            for key, value in (
                ("train_boundary", args.train_boundary_targets),
                ("val_boundary", args.val_boundary_targets),
                ("train_tokens", args.train_token_targets),
                ("val_tokens", args.val_token_targets),
            )
            if value
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _save_target_arrays(dataset: AlignedFeatureDataset, cache_dir: Path) -> None:
    boundary_targets = np.stack([
        dataset.boundary_map.get(
            clip_id, np.zeros((8, 2), dtype=np.float32)
        )
        for clip_id in dataset.clip_ids
    ]).astype(np.float32, copy=False)
    token_labels = np.stack([
        dataset.token_map.get(
            clip_id, np.full(8, -100, dtype=np.int64)
        )
        for clip_id in dataset.clip_ids
    ]).astype(np.int64, copy=False)
    np.save(cache_dir / "labels.npy", np.asarray(dataset.labels, dtype=np.int64))
    np.save(cache_dir / "boundary_targets.npy", boundary_targets)
    np.save(cache_dir / "token_labels.npy", token_labels)
    (cache_dir / "clip_ids.json").write_text(
        json.dumps(dataset.clip_ids, ensure_ascii=False), encoding="utf-8"
    )


def _create_feature_cache(dataset: AlignedFeatureDataset, cache_dir: Path,
                          signature: str, split: str, backbones: dict,
                          device: torch.device, batch_size: int) -> None:
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(
        prefix=f".{split}-feature-cache-", dir=cache_dir.parent
    ))
    arrays = {}
    offset = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, drop_last=False)
    try:
        with torch.inference_mode():
            for batch in loader:
                batch_ids = list(batch[4])
                expected_ids = dataset.clip_ids[offset:offset + len(batch_ids)]
                if batch_ids != expected_ids:
                    raise ValueError(f"{split} feature-cache clip order changed")
                features, labels, quality, _, _ = extract_feature_batch(
                    batch, backbones, device
                )
                end = offset + len(batch_ids)
                if not torch.equal(
                        labels.cpu(),
                        torch.as_tensor(dataset.labels[offset:end], dtype=torch.long)):
                    raise ValueError(f"{split} labels changed during feature extraction")
                for modality in MODALITIES:
                    feature_values = features[modality].detach().cpu().numpy()
                    quality_values = quality[modality].detach().cpu().numpy()
                    if not np.isfinite(feature_values).all():
                        raise ValueError(
                            f"Non-finite {modality} features in {split} cache"
                        )
                    if not np.isfinite(quality_values).all():
                        raise ValueError(
                            f"Non-finite {modality} quality values in {split} cache"
                        )
                    if f"features_{modality}" not in arrays:
                        arrays[f"features_{modality}"] = np.lib.format.open_memmap(
                            temporary_dir / f"features_{modality}.npy",
                            mode="w+", dtype=np.float32,
                            shape=(len(dataset), *feature_values.shape[1:]),
                        )
                        arrays[f"quality_{modality}"] = np.lib.format.open_memmap(
                            temporary_dir / f"quality_{modality}.npy",
                            mode="w+", dtype=np.float32,
                            shape=(len(dataset), *quality_values.shape[1:]),
                        )
                    feature_array = arrays[f"features_{modality}"]
                    quality_array = arrays[f"quality_{modality}"]
                    if feature_array.shape[1:] != feature_values.shape[1:]:
                        raise ValueError(
                            f"{modality} feature shape changed in {split} cache"
                        )
                    if quality_array.shape[1:] != quality_values.shape[1:]:
                        raise ValueError(
                            f"{modality} quality shape changed in {split} cache"
                        )
                    feature_array[offset:end] = feature_values.astype(
                        np.float32, copy=False
                    )
                    quality_array[offset:end] = quality_values.astype(
                        np.float32, copy=False
                    )
                offset = end
        if offset != len(dataset):
            raise RuntimeError(
                f"{split} cache wrote {offset} of {len(dataset)} clips"
            )
        for array in arrays.values():
            array.flush()
        arrays.clear()
        _save_target_arrays(dataset, temporary_dir)
        metadata = {
            "format_version": FEATURE_CACHE_FORMAT_VERSION,
            "signature": signature,
            "split": split,
            "samples": len(dataset),
            "feature_shapes": {
                modality: list(np.load(
                    temporary_dir / f"features_{modality}.npy",
                    mmap_mode="r",
                ).shape[1:])
                for modality in MODALITIES
            },
        }
        (temporary_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        try:
            os.replace(temporary_dir, cache_dir)
        except OSError:
            if not cache_dir.is_dir():
                raise
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def _validate_feature_cache(
    cache: CachedFeatureDataset,
    dataset: AlignedFeatureDataset,
    split: str,
    feature_dims: dict[str, int],
) -> None:
    metadata = json.loads(
        (cache.cache_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get("split") != split:
        raise ValueError(f"Feature cache split mismatch: {cache.cache_dir}")
    expected_boundaries = np.stack([
        dataset.boundary_map.get(
            clip_id, np.zeros((8, 2), dtype=np.float32)
        )
        for clip_id in dataset.clip_ids
    ]).astype(np.float32, copy=False)
    expected_tokens = np.stack([
        dataset.token_map.get(
            clip_id, np.full(8, -100, dtype=np.int64)
        )
        for clip_id in dataset.clip_ids
    ]).astype(np.int64, copy=False)
    if not np.array_equal(cache.boundaries, expected_boundaries):
        raise ValueError(f"Feature cache boundary targets mismatch: {cache.cache_dir}")
    if not np.array_equal(cache.token_labels, expected_tokens):
        raise ValueError(f"Feature cache token labels mismatch: {cache.cache_dir}")
    for modality, dimension in feature_dims.items():
        if cache.features[modality].shape[1:] != (8, dimension):
            raise ValueError(
                f"Cached {modality} features have shape "
                f"{cache.features[modality].shape[1:]}, expected (8, {dimension})"
            )
        if cache.quality[modality].shape[1:] != (8, 2):
            raise ValueError(
                f"Cached {modality} quality has shape "
                f"{cache.quality[modality].shape[1:]}, expected (8, 2)"
            )


def _feature_cache_probe_error(
    cache: CachedFeatureDataset,
    dataset: AlignedFeatureDataset,
    backbones: dict,
    device: torch.device,
) -> str | None:
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    loader = DataLoader(
        Subset(dataset, indices), batch_size=len(indices), shuffle=False,
        num_workers=0,
    )
    batch = next(iter(loader))
    with torch.inference_mode():
        features, _, quality, _, _ = extract_feature_batch(
            batch, backbones, device
        )
    for modality in MODALITIES:
        cached_features = np.asarray(cache.features[modality][indices])
        current_features = features[modality].detach().cpu().numpy()
        relative_error = float(
            np.linalg.norm(cached_features - current_features)
            / max(np.linalg.norm(cached_features), 1e-12)
        )
        if not np.isfinite(relative_error) or relative_error > 5e-3:
            return (
                f"{modality} feature probe relative error "
                f"{relative_error:.6g} exceeds 0.005"
            )
        cached_quality = np.asarray(cache.quality[modality][indices])
        current_quality = quality[modality].detach().cpu().numpy()
        if not np.allclose(
                cached_quality, current_quality, rtol=1e-5, atol=1e-5):
            return f"{modality} quality probe does not match"
    return None


def _find_compatible_feature_cache(
    dataset: AlignedFeatureDataset,
    cache_root: Path,
    signature: str,
    split: str,
    feature_dims: dict[str, int],
    backbones: dict,
    device: torch.device,
) -> CachedFeatureDataset | None:
    if not cache_root.is_dir():
        return None
    matches = []
    for candidate_root in sorted(cache_root.iterdir()):
        if (not candidate_root.is_dir()
                or candidate_root.name == signature):
            continue
        cache_dir = candidate_root / split
        metadata_path = cache_dir / "metadata.json"
        if not metadata_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            candidate_signature = metadata.get("signature")
            if (candidate_signature != candidate_root.name
                    or metadata.get("split") != split):
                raise ValueError("cache metadata does not match its directory")
            cache = CachedFeatureDataset(
                cache_dir, candidate_signature, dataset.clip_ids, dataset.labels
            )
            _validate_feature_cache(cache, dataset, split, feature_dims)
        except (OSError, ValueError) as exc:
            print(
                f"[Feature cache] Skipping incompatible {cache_dir}: {exc}",
                flush=True,
            )
            continue
        probe_error = _feature_cache_probe_error(
            cache, dataset, backbones, device
        )
        if probe_error:
            print(
                f"[Feature cache] Skipping incompatible {cache_dir}: "
                f"{probe_error}",
                flush=True,
            )
            continue
        matches.append(cache)
    if len(matches) > 1:
        paths = ", ".join(str(cache.cache_dir) for cache in matches)
        raise RuntimeError(
            f"Multiple compatible {split} feature caches found: {paths}"
        )
    return matches[0] if matches else None


def _get_feature_cache(dataset: AlignedFeatureDataset, cache_root: Path,
                       signature: str, split: str, backbones: dict,
                       feature_dims: dict[str, int], device: torch.device,
                       batch_size: int) -> CachedFeatureDataset:
    cache_dir = cache_root / signature / split
    if cache_dir.exists():
        print(f"[Feature cache] Reusing {split}: {cache_dir}", flush=True)
        cache = CachedFeatureDataset(
            cache_dir, signature, dataset.clip_ids, dataset.labels
        )
        _validate_feature_cache(cache, dataset, split, feature_dims)
        return cache
    compatible_cache = _find_compatible_feature_cache(
        dataset, cache_root, signature, split, feature_dims, backbones, device
    )
    if compatible_cache is not None:
        print(
            f"[Feature cache] Reusing verified {split} cache despite a "
            f"fingerprint change: {compatible_cache.cache_dir}",
            flush=True,
        )
        return compatible_cache
    else:
        print(
            f"[Feature cache] Extracting frozen-backbone features once for "
            f"{split} ({len(dataset)} clips).",
            flush=True,
        )
        _create_feature_cache(
            dataset, cache_dir, signature, split, backbones, device, batch_size
        )
        cache = CachedFeatureDataset(
            cache_dir, signature, dataset.clip_ids, dataset.labels
        )
        _validate_feature_cache(cache, dataset, split, feature_dims)
        return cache


def _move_cached_batch(batch, device: torch.device,
                       modalities: tuple[str, ...] = MODALITIES):
    features, labels, quality, boundary, token_labels = batch
    return (
        {name: features[name].to(device) for name in modalities},
        labels.to(device),
        {name: quality[name].to(device) for name in modalities},
        boundary.to(device),
        token_labels.to(device),
    )


def _sample_modality_keep_mask(
    batch_size: int,
    modality_count: int,
    probability: float,
    mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if mode == "one_modality_per_sample":
        selected = torch.rand(batch_size, device=device) < probability
        dropped_modality = torch.randint(
            modality_count, (batch_size,), device=device
        )
        keep = torch.ones(
            batch_size, modality_count, dtype=torch.bool, device=device
        )
        rows = selected.nonzero(as_tuple=True)[0]
        keep[rows, dropped_modality[rows]] = False
        return keep, selected, dropped_modality

    keep = torch.rand(batch_size, modality_count, device=device) >= probability
    missing_rows = ~keep.any(dim=1)
    if missing_rows.any():
        keep[missing_rows, torch.randint(
            0, modality_count, (int(missing_rows.sum()),), device=device
        )] = True
    return keep, None, None


def _apply_modality_keep_mask(
    features: dict[str, torch.Tensor],
    quality: dict[str, torch.Tensor],
    keep: torch.Tensor,
    modalities: tuple[str, ...],
) -> None:
    for index, name in enumerate(modalities):
        mask = keep[:, index].view(-1, 1, 1).to(features[name].dtype)
        features[name] = features[name] * mask
        quality[name] = quality[name] * mask


def contrastive_alignment_loss(embeddings: dict[str, torch.Tensor],
                               temperature: float = 0.1,
                               augmentation_std: float = 0.05,
                               modalities: tuple[str, ...] = MODALITIES) -> torch.Tensor:
    """NT-Xent over two augmented views and same-sample modality embeddings."""
    values = torch.stack([embeddings[name] for name in modalities], dim=1)
    b, modalities, dim = values.shape
    view_a = F.normalize(values + torch.randn_like(values) * augmentation_std, dim=-1)
    view_b = F.normalize(values + torch.randn_like(values) * augmentation_std, dim=-1)
    views = torch.stack([view_a, view_b], dim=0).reshape(2 * b * modalities, dim)
    sample_ids = torch.arange(b, device=values.device).repeat_interleave(modalities).repeat(2)
    similarity = views @ views.T / temperature
    eye = torch.eye(len(views), dtype=torch.bool, device=views.device)
    positives = (sample_ids[:, None] == sample_ids[None, :]) & ~eye
    similarity = similarity.masked_fill(eye, -torch.inf)
    log_denominator = torch.logsumexp(similarity, dim=1)
    log_positive = torch.logsumexp(similarity.masked_fill(~positives, -torch.inf), dim=1)
    return (log_denominator - log_positive).mean()


def quality_attention_target(quality: dict[str, torch.Tensor], tokens: int,
                             modalities: tuple[str, ...] = MODALITIES):
    scores = []
    for name in modalities:
        q = F.adaptive_avg_pool1d(quality[name].transpose(1, 2), tokens).transpose(1, 2)
        if name == "imu":
            score = q[..., 0]
        else:
            score = q[..., 0] - q[..., 1]
        scores.append(score)
    return torch.stack(scores, dim=-1).softmax(dim=-1)


def attention_supervision_loss(attention_maps, target):
    modality_maps = torch.stack([entry["modality"].mean(dim=2)
                                 for entry in attention_maps], dim=0).mean(dim=0)
    predicted = modality_maps.clamp_min(1e-8)
    return F.kl_div(predicted.log(), target, reduction="none").sum(dim=-1).mean()


def boundary_binary_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    token_labels: torch.Tensor | None = None,
) -> torch.Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if token_labels is None:
        return losses.mean()
    valid_tokens = token_labels.ne(-100).unsqueeze(-1).expand_as(losses)
    if not valid_tokens.any():
        return logits.sum() * 0.0
    return losses[valid_tokens].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="x_view")
    ap.add_argument("--manifest-root", default="data/processed/MMAct/manifests/protocols")
    ap.add_argument("--manifest-dir", default=None,
                    help="Direct train.csv/val.csv directory, e.g. continuous windows")
    ap.add_argument("--rgb-run", required=True)
    ap.add_argument("--skeleton-run", required=True)
    ap.add_argument("--imu-run", required=True)
    ap.add_argument("--rgb-data-cfg", default="configs/data/rgb_mmact.yaml")
    ap.add_argument("--skeleton-data-cfg", default="configs/data/skeleton_mmact.yaml")
    ap.add_argument("--imu-data-cfg", default="configs/data/imu_mmact.yaml")
    ap.add_argument("--skeleton-stream", default=None)
    ap.add_argument("--feature-set", default=None)
    ap.add_argument("--classes-cfg", default="configs/classes_mmact.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--aux-weight", type=float, default=0.2)
    ap.add_argument("--ftmt-warmup-epochs", type=int, default=5,
                    help="Train FTMT/action with equal modality weights before learning reliability gates")
    ap.add_argument("--attention-weight", type=float, default=0.0,
                    help="Optional KL supervision from measured modality quality")
    ap.add_argument("--contrastive-weight", type=float, default=0.0,
                    help="Optional cross-modal NT-Xent objective")
    ap.add_argument("--boundary-weight", type=float, default=1.0)
    ap.add_argument("--fine-tune-backbones", action="store_true",
                    help="Jointly optimize pretrained modality encoders and FTMT")
    ap.add_argument("--train-boundary-targets", default=None,
                    help="CSV clip_id,token_idx,start,end with 8 GT token rows per train clip")
    ap.add_argument("--val-boundary-targets", default=None,
                    help="Matching CSV for validation; required with train boundary targets")
    ap.add_argument("--train-token-targets", default=None,
                    help="CSV clip_id,token_idx,class_id for eight token labels per clip")
    ap.add_argument("--val-token-targets", default=None,
                    help="Matching validation token-label CSV")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--variant", choices=sorted(FUSION_VARIANTS), default="D4")
    ap.add_argument("--modalities", nargs="+", choices=MODALITIES, default=None,
                    help="Modalities used by the fusion model (default: all three)")
    ap.add_argument("--selected-temporal-operator",
                    choices=("self", "causal", "local", "conv"), default="self",
                    help="Stage B winner used by Stage C/D variants")
    ap.add_argument("--selected-modality-operator",
                    choices=("self", "cross", "gate"), default="self",
                    help="Stage B winner used by Stage C/D variants")
    ap.add_argument("--residual-base-operator",
                    choices=("concat", "sum", "fixed", "global", "learned",
                             "quality_gate"), default="quality_gate",
                    help="Stage C winner used by Stage D residual variants")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modality-dropout", type=float, default=0.0,
                    help="Training-time per-sample modality dropout probability")
    ap.add_argument(
        "--modality-dropout-mode",
        choices=("independent_per_modality", "one_modality_per_sample"),
        default="independent_per_modality",
        help="Drop modalities independently, or drop exactly one modality on selected samples",
    )
    ap.add_argument("--feature-noise-std", type=float, default=0.0,
                    help="Training-time Gaussian corruption on temporal features")
    ap.add_argument("--output-root", default="outputs/runs",
                    help="Root for this fusion training run")
    ap.add_argument("--feature-cache-root", default="outputs/cache/fusion_features",
                    help="Persistent frozen-backbone feature-cache directory")
    ap.add_argument("--cache-only", action="store_true",
                    help="Build/reuse train and validation feature caches, then exit")
    args = ap.parse_args()

    if args.num_workers < 0:
        ap.error("--num-workers must be nonnegative")
    selected_modalities = tuple(args.modalities or MODALITIES)
    if len(selected_modalities) not in (2, 3) or len(set(selected_modalities)) != len(selected_modalities):
        ap.error("--modalities must select two distinct modalities or all three")
    if not 0 <= args.modality_dropout < 1:
        ap.error("--modality-dropout must be in [0, 1)")
    if args.variant in {"C7-MD", "R0"}:
        if set(selected_modalities) != set(MODALITIES):
            ap.error(f"{args.variant} requires all three modalities")
        if args.modality_dropout_mode != "one_modality_per_sample":
            ap.error(
                f"{args.variant} requires "
                "--modality-dropout-mode one_modality_per_sample"
            )
        if args.modality_dropout <= 0:
            ap.error(f"{args.variant} requires --modality-dropout greater than 0")
    elif args.modality_dropout_mode != "independent_per_modality":
        ap.error(
            "one_modality_per_sample mode is reserved for C7-MD and R0"
        )
    if args.fine_tune_backbones:
        raise ValueError(
            "--fine-tune-backbones is incompatible with a static feature cache"
        )
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    base = (
        Path(args.manifest_dir) if args.manifest_dir else
        Path(args.manifest_root) / args.protocol / "alignment"
    )
    train_manifest, val_manifest = base / "train.csv", base / "val.csv"
    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError(
            f"Expected aligned train.csv and val.csv under {base}"
        )
    if bool(args.train_boundary_targets) != bool(args.val_boundary_targets):
        raise ValueError("Provide both train and validation boundary-target CSVs, or neither")
    if bool(args.train_token_targets) != bool(args.val_token_targets):
        raise ValueError("Provide both train and validation token-label CSVs, or neither")
    if args.variant == "X4" and not args.train_boundary_targets:
        raise ValueError("X4 boundary-head benchmark requires split-specific boundary CSVs")
    if args.variant == "X5" and not args.train_token_targets and not args.manifest_dir:
        raise ValueError("X5 token-supervision benchmark requires token-label CSVs")

    imu_run_cfg = _load_yaml(Path(args.imu_run) / "config.yaml")
    feature_set = args.feature_set or imu_run_cfg.get("feature_set", "gravity_jerk")
    # Compute global normalization only on training recordings.
    stats = compute_stats(str(train_manifest), feature_set=feature_set,
                          sampling_rate=float(_load_yaml(args.imu_data_cfg)
                                              ["sensor"]["sampling_rate"]))
    backbones, dims, stream = _load_backbones(args, device, stats)
    train_ds = AlignedFeatureDataset(train_manifest, args.rgb_data_cfg,
                                     args.skeleton_data_cfg, args.imu_data_cfg,
                                     stream, feature_set, stats,
                                     args.train_boundary_targets, args.train_token_targets)
    val_ds = AlignedFeatureDataset(val_manifest, args.rgb_data_cfg,
                                   args.skeleton_data_cfg, args.imu_data_cfg,
                                   stream, feature_set, stats,
                                   args.val_boundary_targets, args.val_token_targets)
    if bool(train_ds.boundary_map) != bool(val_ds.boundary_map):
        raise ValueError(
            "Train and validation manifests must both provide boundary targets"
        )
    use_boundary_targets = bool(train_ds.boundary_map)
    benchmark_cfg = _load_yaml("configs/fusion/feature_benchmark.yaml")
    selected_arches = (benchmark_cfg.get("fusion", {})
                       .get("architectures", {}))
    if not selected_arches:
        selected_arches = benchmark_cfg.get("backbones", {}).get(
            "architectures", {}
        )
    actual_arches = {
        "rgb": _load_yaml(Path(args.rgb_run) / "config.yaml").get("model", {}).get("arch", "mc3_18"),
        "skeleton": torch.load(Path(args.skeleton_run) / "best.pt",
                                map_location="cpu", weights_only=False).get(
                                    "arch", _load_yaml(Path(args.skeleton_run) / "config.yaml")
                                    .get("model", {}).get("arch", "ctrgcn_head")),
        "imu": _load_yaml(Path(args.imu_run) / "config.yaml").get("model", {}).get(
            "arch", _load_yaml(Path(args.imu_run) / "config.yaml").get("model", {}).get("name", "tcn")),
    }
    for modality, allowed in selected_arches.items():
        if allowed and actual_arches.get(modality) not in set(allowed):
            raise ValueError(
                f"{modality} checkpoint architecture {actual_arches.get(modality)!r} "
                f"is outside the benchmark selection {allowed}")
    for modality, run_dir in (("rgb", args.rgb_run),
                              ("skeleton", args.skeleton_run),
                              ("imu", args.imu_run)):
        ckpt_cfg = _load_yaml(Path(run_dir) / "config.yaml")
        run_protocol = ckpt_cfg.get("protocol", ckpt_cfg.get("split"))
        if run_protocol and run_protocol != args.protocol:
            raise ValueError(
                f"{modality} checkpoint protocol {run_protocol!r} != {args.protocol!r}")
    num_classes = len(load_class_names(args.classes_cfg))
    if any(count != num_classes for _, count in backbones.values()):
        raise ValueError("Checkpoint class count does not match classes config")
    for dataset in (train_ds, val_ds):
        if dataset.token_map and any(
                np.any(labels >= num_classes) for labels in dataset.token_map.values()):
            raise ValueError("Token target class_id is outside the configured class range")
    use_token_targets = bool(train_ds.token_map)
    if use_token_targets != bool(val_ds.token_map):
        raise ValueError("Train and validation manifests must both provide token labels")

    feature_signature = _feature_cache_signature(
        args, train_manifest, val_manifest, feature_set, stream, train_ds, val_ds,
        stats,
    )
    feature_cache_root = Path(args.feature_cache_root)
    if not feature_cache_root.is_absolute():
        feature_cache_root = ROOT / feature_cache_root
    train_ds = _get_feature_cache(
        train_ds, feature_cache_root, feature_signature, "train", backbones,
        dims, device, args.batch_size
    )
    val_ds = _get_feature_cache(
        val_ds, feature_cache_root, feature_signature, "val", backbones,
        dims, device, args.batch_size
    )
    if args.cache_only:
        used_signatures = {
            train_ds.cache_dir.parent.name,
            val_ds.cache_dir.parent.name,
        }
        print(
            f"[Feature cache] Ready for {args.protocol}: "
            f"{', '.join(sorted(used_signatures))}",
            flush=True,
        )
        return
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=False,
                            persistent_workers=args.num_workers > 0)
    variant_cfg = dict(FUSION_VARIANTS[args.variant])
    quality_dim = int(variant_cfg.pop("quality_dim", 2))
    if args.variant.startswith(("F", "R")):
        variant_cfg["temporal_operator"] = args.selected_temporal_operator
        variant_cfg["modality_operator"] = args.selected_modality_operator
    if args.variant.startswith("R"):
        variant_cfg["fusion_method"] = args.residual_base_operator
    model_dims = {name: dims[name] for name in selected_modalities}
    model = ReliabilityAwareHierarchicalFusion(
        model_dims, num_classes=num_classes, d_model=256, tokens=8, heads=4,
        depth=2, quality_dim=quality_dim, dropout=0.1,
        boundary_head=use_boundary_targets, modalities=selected_modalities,
        **variant_cfg).to(device)
    modality_dropout_config = {
        "mode": args.modality_dropout_mode,
        "probability": args.modality_dropout,
    }
    if args.modality_dropout_mode == "one_modality_per_sample":
        modality_dropout_config.update({
            "sampling_unit": "sample",
            "missing_modality_selection": "uniform",
            "expected_full_modality_fraction": 1.0 - args.modality_dropout,
            "expected_single_missing_fraction": args.modality_dropout,
            "expected_missing_fraction_per_modality": (
                args.modality_dropout / len(selected_modalities)
            ),
            "expected_multiple_missing_fraction": 0.0,
            "expected_all_missing_fraction": 0.0,
        })
    else:
        modality_dropout_config["probability_per_modality"] = args.modality_dropout
    has_learned_gate = model.reliability_gate is not None
    warmup_epochs = (max(0, min(args.ftmt_warmup_epochs, args.epochs))
                     if args.variant in {"D4", "D6", "D7", "E1", "E2", "E3", "E6", "E7",
                                         "E8", "E9", "E10", "F4", "F5", "R0", "R1",
                                         "R2", "X1", "X2", "X3", "X4", "X5"}
                     else 0)
    if warmup_epochs and has_learned_gate:
        # Zero gate logits produce uniform modality weights during FTMT warm-up.
        nn.init.zeros_(model.reliability_gate[-1].weight)
        nn.init.zeros_(model.reliability_gate[-1].bias)
        model.reliability_gate.requires_grad_(False)
    trainable_parameters = list(model.parameters())
    if args.fine_tune_backbones:
        trainable_parameters += [p for backbone, _ in backbones.values()
                                 for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr,
                                  weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    run = RunLogger("hierarchical_fusion", output_root=args.output_root, config={
        "protocol": args.protocol, "modalities": list(selected_modalities),
        "manifest_dir": (
            str(Path(args.manifest_dir).resolve()) if args.manifest_dir else None
        ),
        "manifest_root": str(Path(args.manifest_root).resolve()),
        "classes_cfg": str(Path(args.classes_cfg).resolve()),
        "imu_data_cfg": str(Path(args.imu_data_cfg).resolve()),
        "rgb_data_cfg": str(Path(args.rgb_data_cfg).resolve()),
        "skeleton_data_cfg": str(Path(args.skeleton_data_cfg).resolve()),
        "backbone_runs": {"rgb": args.rgb_run, "skeleton": args.skeleton_run,
                          "imu": args.imu_run},
        "skeleton_stream": stream, "imu_feature_set": feature_set,
        "feature_dims": model_dims, "d_model": 256, "tokens": 8, "heads": 4,
        "depth": 2, "auxiliary_loss_weight": args.aux_weight,
        "quality_dim": quality_dim, "dropout": 0.1,
        "variant": args.variant, "variant_config": {
            "fusion_method": model.fusion_method,
            "residual_mode": model.residual_mode,
            "temporal_attention": all(x.use_temporal_attention for x in model.ftmt),
            "modality_attention": all(x.use_modality_attention for x in model.ftmt),
            "temporal_operator": model.ftmt[0].temporal_operator,
            "modality_operator": model.ftmt[0].modality_operator,
            "use_modality_embedding": model.use_modality_embedding,
            "use_time_embedding": model.use_time_embedding,
            "use_auxiliary": model.use_auxiliary,
            "modalities": list(selected_modalities),
        },
        "ftmt_warmup_epochs": warmup_epochs,
        "attention_weight": args.attention_weight,
        "contrastive_weight": args.contrastive_weight,
        "boundary_head": use_boundary_targets,
        "residual_fusion": model.residual_fusion,
        "boundary_weight": args.boundary_weight,
        "fine_tune_backbones": args.fine_tune_backbones,
        "feature_cache_root": str(feature_cache_root),
        "feature_cache_signature": feature_signature,
        "feature_cache_used_signatures": {
            "train": train_ds.cache_dir.parent.name,
            "val": val_ds.cache_dir.parent.name,
        },
        "num_workers": args.num_workers,
        "seed": args.seed, "modality_dropout": args.modality_dropout,
        "modality_dropout_config": modality_dropout_config,
        "feature_noise_std": args.feature_noise_std,
    }, tag=args.tag)

    best_f1, best_accuracy, best_weighted_f1, stale = -1.0, 0.0, 0.0, 0
    modality_dropout_counts = torch.zeros(
        len(selected_modalities), dtype=torch.long, device=device
    )
    modality_dropout_sample_opportunities = 0
    for epoch in range(args.epochs):
        if epoch == warmup_epochs and warmup_epochs and has_learned_gate:
            model.reliability_gate.requires_grad_(True)
            run.info("[Stage] Fusion gate unfrozen; learning token-wise modality weights")
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            features, labels, quality, boundary, token_labels = _move_cached_batch(
                batch, device, selected_modalities
            )
            if args.feature_noise_std > 0:
                features = {name: value + torch.randn_like(value) * args.feature_noise_std
                            for name, value in features.items()}
            if args.modality_dropout > 0:
                keep, selected_for_dropout, dropped_modality = (
                    _sample_modality_keep_mask(
                        labels.shape[0], len(selected_modalities),
                        args.modality_dropout, args.modality_dropout_mode, device,
                    )
                )
                if selected_for_dropout is not None:
                    modality_dropout_sample_opportunities += labels.shape[0]
                    modality_ids = torch.arange(
                        len(selected_modalities), device=device
                    )
                    modality_dropout_counts += (
                        selected_for_dropout[:, None]
                        & dropped_modality[:, None].eq(modality_ids)
                    ).sum(dim=0)
                _apply_modality_keep_mask(
                    features, quality, keep, selected_modalities
                )
            output = model(features, quality,
                           return_attention=args.attention_weight > 0)
            k = output["action_logits"].shape[1]
            if use_token_targets:
                action_loss = nn.functional.cross_entropy(
                    output["action_logits"].reshape(-1, num_classes),
                    token_labels.reshape(-1), ignore_index=-100)
            else:
                action_loss = criterion(output["action_logits"].reshape(-1, num_classes),
                                        labels[:, None].expand(-1, k).reshape(-1))
            aux_loss = sum(criterion(logits, labels)
                           for logits in output["auxiliary_logits"].values()) / len(selected_modalities)
            loss = action_loss + args.aux_weight * aux_loss
            if args.attention_weight > 0:
                target = quality_attention_target(quality, k, selected_modalities)
                loss = loss + args.attention_weight * attention_supervision_loss(
                    output["attention_maps"], target)
            if args.contrastive_weight > 0:
                loss = loss + args.contrastive_weight * contrastive_alignment_loss(
                    output["contrastive_embeddings"], modalities=selected_modalities)
            if model.boundary_head is not None:
                loss = loss + args.boundary_weight * boundary_binary_cross_entropy(
                    output["boundary_logits"], boundary,
                    token_labels if use_token_targets else None,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()
            total_loss += float(loss.detach())

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                features, labels, quality, boundary, token_labels = _move_cached_batch(
                    batch, device, selected_modalities
                )
                output = model(features, quality)
                if use_token_targets:
                    valid = token_labels != -100
                    y_true.extend(token_labels[valid].cpu().tolist())
                    y_pred.extend(output["action_logits"].argmax(dim=-1)[valid].cpu().tolist())
                else:
                    logits = output["action_logits"].mean(dim=1)
                    y_true.extend(labels.cpu().tolist())
                    y_pred.extend(logits.argmax(dim=-1).cpu().tolist())
        if not y_true:
            raise ValueError(f"No valid validation targets for {args.protocol}")
        score = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        run.info(f"[E{epoch + 1:03d}] loss={total_loss / max(1, len(train_loader)):.4f} "
                 f"val_macro_f1={score:.4f}")
        if score > best_f1:
            best_f1, best_accuracy, best_weighted_f1, stale = score, accuracy, weighted_f1, 0
            checkpoint = {"fusion_version": 2,
                        "model_state": model.state_dict(), "epoch": epoch + 1,
                        "best_f1": score, "num_classes": num_classes,
                        "best_accuracy": accuracy, "best_weighted_f1": weighted_f1,
                        "feature_dims": model_dims, "modalities": list(selected_modalities),
                        "stream": stream,
                        "feature_set": feature_set,
                        "variant": args.variant,
                        "seed": args.seed,
                        "modality_dropout_config": modality_dropout_config,
                        "fine_tuned_backbones": bool(args.fine_tune_backbones)}
            if args.fine_tune_backbones:
                checkpoint["backbone_states"] = {
                    name: backbone.state_dict()
                    for name, (backbone, _) in backbones.items()
                }
            torch.save(checkpoint, run.path / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    modality_dropout_observed = None
    if args.modality_dropout_mode == "one_modality_per_sample":
        missing_counts = modality_dropout_counts.cpu().tolist()
        dropped_sample_count = sum(missing_counts)
        total_samples = modality_dropout_sample_opportunities
        modality_dropout_observed = {
            "sample_presentations": total_samples,
            "full_modality_presentations": total_samples - dropped_sample_count,
            "full_modality_fraction": (
                (total_samples - dropped_sample_count) / total_samples
                if total_samples else 0.0
            ),
            "single_missing_fraction": (
                dropped_sample_count / total_samples if total_samples else 0.0
            ),
            "missing_count_by_modality": dict(zip(
                selected_modalities, missing_counts
            )),
            "missing_fraction_by_modality": {
                name: (count / total_samples if total_samples else 0.0)
                for name, count in zip(selected_modalities, missing_counts)
            },
            "multiple_missing_fraction": 0.0,
            "all_missing_fraction": 0.0,
        }
    (run.path / "summary.json").write_text(json.dumps({
        "best_val_macro_f1": best_f1,
        "variant": args.variant, "modalities": list(selected_modalities),
        "modality_dropout_config": modality_dropout_config,
        "modality_dropout_observed": modality_dropout_observed,
        "seed": args.seed,
        "best_val_accuracy": best_accuracy,
        "best_val_weighted_f1": best_weighted_f1,
        "fusion_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_fusion_parameters": sum(parameter.numel() for parameter in model.parameters()
                                            if parameter.requires_grad),
        "variant_config": {
            "fusion_method": model.fusion_method,
            "residual_mode": model.residual_mode,
            "temporal_operator": model.ftmt[0].temporal_operator,
            "modality_operator": model.ftmt[0].modality_operator,
            "temporal_attention": all(layer.use_temporal_attention for layer in model.ftmt),
            "modality_attention": all(layer.use_modality_attention for layer in model.ftmt),
        },
        "train_samples": len(train_ds), "val_samples": len(val_ds),
    }, indent=2), encoding="utf-8")
    # Measure fusion-only forward latency on already-extracted features.
    model.eval()
    latency_batch = next(iter(val_loader))
    with torch.no_grad():
        latency_features, _, latency_quality, _, _ = _move_cached_batch(
            latency_batch, device, selected_modalities
        )
        for _ in range(5):
            model(latency_features, latency_quality)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        repetitions = 30
        for _ in range(repetitions):
            model(latency_features, latency_quality)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency_ms = (time.perf_counter() - started) * 1000 / repetitions
    summary_path = run.path / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["fusion_latency_ms_per_batch"] = latency_ms
    summary["fusion_latency_ms_per_sample"] = latency_ms / len(latency_batch[3])
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    run.info(f"Fusion checkpoint: {run.path / 'best.pt'}")


if __name__ == "__main__":
    main()

