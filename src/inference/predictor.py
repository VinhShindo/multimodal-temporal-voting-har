"""Checkpoint-faithful predictors for continuous MMAct inference."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml


MODALITIES = ("skeleton", "imu", "rgb")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_config(run_dir: Path) -> dict:
    config_path = run_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model config: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid model config: {config_path}")
    return config


def _usable_skeleton_window(window: np.ndarray | None, entry: dict) -> bool:
    if window is None:
        return False
    num_joints = int(entry.get("num_joints", 17))
    if window.ndim != 3 or window.shape[1:] != (num_joints, 3):
        raise ValueError(
            f"Expected skeleton window shape (T, {num_joints}, 3), "
            f"got {window.shape}"
        )
    if len(window) < 5 or not np.isfinite(window).all():
        return False
    return not entry.get("has_confidence", True) or bool(
        np.any(window[:, :, 2] >= 0.1)
    )


def select_best_benchmark_runs(
    benchmark_root: Path | str,
    protocol: str,
) -> tuple[dict[str, Path], dict[str, dict]]:
    benchmark_root = Path(benchmark_root).expanduser()
    if not benchmark_root.is_absolute():
        benchmark_root = PROJECT_ROOT / benchmark_root

    selected_runs: dict[str, Path] = {}
    selections: dict[str, dict] = {}
    for modality in MODALITIES:
        modality_root = benchmark_root / modality
        if not modality_root.is_dir():
            raise FileNotFoundError(
                f"Missing {modality} benchmark directory: {modality_root}"
            )

        result_paths = sorted(
            run_dir / "results.csv"
            for run_dir in modality_root.iterdir()
            if run_dir.is_dir()
            and run_dir.name.startswith(f"{protocol}_")
            and (run_dir / "results.csv").is_file()
        )
        if not result_paths:
            raise FileNotFoundError(
                f"No {modality} benchmark results for protocol {protocol!r} "
                f"under {modality_root}"
            )

        candidates = []
        missing_checkpoints = []
        for results_path in result_paths:
            with results_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                required_columns = {
                    "split", "result_type", "f1_macro", "accuracy", "run_dir",
                    "architecture",
                }
                missing_columns = required_columns - set(reader.fieldnames or ())
                if missing_columns:
                    raise ValueError(
                        f"{results_path}: missing benchmark columns "
                        f"{sorted(missing_columns)}"
                    )
                for row in reader:
                    if (
                        row["split"] != protocol
                        or row["result_type"] != "single"
                    ):
                        continue
                    run_value = row["run_dir"].strip()
                    if not run_value:
                        raise ValueError(f"{results_path}: benchmark row has no run_dir")
                    run_dir = Path(run_value).expanduser()
                    if not run_dir.is_absolute():
                        run_dir = PROJECT_ROOT / run_dir
                    run_dir = run_dir.resolve()
                    f1_macro = float(row["f1_macro"])
                    accuracy = float(row["accuracy"])
                    if not math.isfinite(f1_macro) or not math.isfinite(accuracy):
                        raise ValueError(
                            f"{results_path}: non-finite benchmark score for {run_dir}"
                        )

                    config_path = run_dir / "config.yaml"
                    checkpoint_path = run_dir / "best.pt"
                    if not config_path.is_file() or not checkpoint_path.is_file():
                        missing_checkpoints.append(str(checkpoint_path))
                        continue
                    config = _read_config(run_dir)
                    if config.get("protocol") != protocol:
                        raise ValueError(
                            f"{results_path}: {run_dir} uses protocol "
                            f"{config.get('protocol')!r}, expected {protocol!r}"
                        )
                    candidates.append({
                        "run_dir": run_dir,
                        "f1_macro": f1_macro,
                        "accuracy": accuracy,
                        "architecture": row["architecture"],
                        "benchmark_results": results_path.resolve(),
                    })

        if not candidates:
            details = (
                f"; checkpoints missing for {missing_checkpoints}"
                if missing_checkpoints else ""
            )
            raise FileNotFoundError(
                f"No runnable {modality} benchmark checkpoint for protocol "
                f"{protocol!r} under {modality_root}{details}"
            )
        best = max(
            candidates,
            key=lambda item: (
                item["f1_macro"],
                item["accuracy"],
                str(item["run_dir"]),
            ),
        )
        selected_runs[modality] = best["run_dir"]
        selections[modality] = {
            "source": "modality_benchmark",
            "run_dir": str(best["run_dir"]),
            "benchmark_results": str(best["benchmark_results"]),
            "architecture": best["architecture"],
            "validation_f1_macro": best["f1_macro"],
            "validation_accuracy": best["accuracy"],
            "missing_checkpoint_candidates": missing_checkpoints,
        }

    return selected_runs, selections


class ContinuousPredictor:
    """Load explicitly selected run checkpoints and reproduce their val transforms."""

    def __init__(
        self,
        run_dirs: dict[str, Path],
        device: str = "cuda",
        manifest_root: Path | str = "data/processed/MMAct/manifests/protocols",
        classes_path: Path | str = "configs/classes_mmact.yaml",
        imu_config_path: Path | str = "configs/data/imu_mmact.yaml",
        rgb_config_path: Path | str = "configs/data/rgb_mmact.yaml",
        fusion_checkpoint: Path | str | None = None,
    ) -> None:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested inference device {device!r}, but CUDA is unavailable"
            )
        missing = set(MODALITIES) - set(run_dirs)
        if missing:
            raise ValueError(f"Missing checkpoint run dirs for {sorted(missing)}")
        self.device = torch.device(device)
        self.manifest_root = Path(manifest_root)
        self.models: dict[str, dict] = {}
        self.checkpoint_selection: dict[str, dict] = {}
        self.class_names, self.num_classes = self._load_class_names(Path(classes_path))
        self.imu_config = yaml.safe_load(
            Path(imu_config_path).read_text(encoding="utf-8")
        )
        self.rgb_config = yaml.safe_load(
            Path(rgb_config_path).read_text(encoding="utf-8")
        )

        for modality in MODALITIES:
            run_dir = Path(run_dirs[modality]).expanduser().resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(
                    f"Selected {modality} run directory not found: {run_dir}"
                )
            config = _read_config(run_dir)
            checkpoint_path = run_dir / "best.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Selected {modality} checkpoint not found: {checkpoint_path}"
                )
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            self.models[modality] = self._build_model(
                modality, run_dir, config, checkpoint
            )
            print(f"[Continuous] {modality}: {run_dir}")

        protocols = {entry["protocol"] for entry in self.models.values()}
        if len(protocols) != 1:
            raise ValueError(
                f"Selected models use different protocols: {sorted(protocols)}"
            )
        self.protocol = protocols.pop()
        self.fusion_model = None
        self.fusion_metadata = None
        if fusion_checkpoint is not None:
            self._load_hierarchical_fusion(Path(fusion_checkpoint))

    @classmethod
    def from_benchmark_results(
        cls,
        benchmark_root: Path | str,
        protocol: str,
        device: str = "cuda",
        run_overrides: dict[str, Path | str] | None = None,
        **kwargs,
    ) -> "ContinuousPredictor":
        run_dirs, selections = select_best_benchmark_runs(
            benchmark_root, protocol
        )
        for modality in MODALITIES:
            if run_overrides and modality in run_overrides:
                run_dir = Path(run_overrides[modality]).expanduser().resolve()
                config = _read_config(run_dir)
                if config.get("protocol") != protocol:
                    raise ValueError(
                        f"Override for {modality} uses protocol "
                        f"{config.get('protocol')!r}, expected {protocol!r}"
                    )
                run_dirs[modality] = run_dir
                selections[modality] = {
                    "source": "explicit_override",
                    "run_dir": str(run_dir),
                }
        predictor = cls(run_dirs=run_dirs, device=device, **kwargs)
        predictor.checkpoint_selection = selections
        return predictor

    @classmethod
    def from_fusion_checkpoint(
        cls,
        fusion_checkpoint: Path | str,
        device: str = "cuda",
        **kwargs,
    ) -> "ContinuousPredictor":
        checkpoint_path = Path(fusion_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Fusion checkpoint does not exist: {checkpoint_path}"
            )
        config_path = checkpoint_path.parent / "config.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Fusion run config does not exist: {config_path}"
            )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        run_dirs = config.get("backbone_runs")
        if not isinstance(run_dirs, dict) or set(MODALITIES) - set(run_dirs):
            raise ValueError(
                f"Fusion config must contain backbone_runs for {MODALITIES}: "
                f"{config_path}"
            )
        resolved_runs = {}
        for modality in MODALITIES:
            run_dir = Path(run_dirs[modality]).expanduser()
            if not run_dir.is_absolute():
                run_dir = PROJECT_ROOT / run_dir
            resolved_runs[modality] = run_dir.resolve()
        for argument, config_key, fallback in (
            ("classes_path", "classes_cfg", "configs/classes_mmact.yaml"),
            ("imu_config_path", "imu_data_cfg", "configs/data/imu_mmact.yaml"),
            ("rgb_config_path", "rgb_data_cfg", "configs/data/rgb_mmact.yaml"),
        ):
            if argument not in kwargs:
                configured_path = Path(config.get(config_key, fallback)).expanduser()
                if not configured_path.is_absolute():
                    configured_path = PROJECT_ROOT / configured_path
                kwargs[argument] = configured_path
        predictor = cls(
            run_dirs=resolved_runs,
            device=device,
            fusion_checkpoint=checkpoint_path,
            **kwargs,
        )
        predictor.checkpoint_selection = {
            modality: {
                "source": "fusion_checkpoint",
                "run_dir": str(run_dir),
            }
            for modality, run_dir in resolved_runs.items()
        }
        return predictor

    def _load_hierarchical_fusion(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if checkpoint.get("fusion_version") != 2:
            raise ValueError(
                f"Unsupported feature-fusion checkpoint: {checkpoint_path}"
            )
        config_path = checkpoint_path.parent / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        self.training_manifest = None
        manifest_dir = config.get("manifest_dir")
        if manifest_dir:
            manifest_path = Path(manifest_dir).expanduser()
            if not manifest_path.is_absolute():
                manifest_path = PROJECT_ROOT / manifest_path
            self.training_manifest = manifest_path.resolve() / "train.csv"
        else:
            manifest_root = Path(config.get(
                "manifest_root", "data/processed/MMAct/manifests/protocols"
            )).expanduser()
            if not manifest_root.is_absolute():
                manifest_root = PROJECT_ROOT / manifest_root
            self.training_manifest = (
                manifest_root / self.protocol / "imu" / "train.csv"
            ).resolve()
        num_classes = int(checkpoint.get("num_classes", 0))
        if num_classes != self.num_classes:
            raise ValueError(
                f"Fusion checkpoint has {num_classes} classes; "
                f"configured labels have {self.num_classes}"
            )
        from src.fusion.hierarchical import ReliabilityAwareHierarchicalFusion

        model_config = {
            "d_model": int(config.get("d_model", 256)),
            "tokens": int(config.get("tokens", 8)),
            "heads": int(config.get("heads", 4)),
            "depth": int(config.get("depth", 2)),
            "quality_dim": int(config.get("quality_dim", 2)),
            "dropout": float(config.get("dropout", 0.1)),
            "boundary_head": bool(config.get("boundary_head", False)),
            "residual_fusion": bool(config.get("residual_fusion", False)),
        }
        model_config.update(config.get("variant_config", {}))
        self.fusion_model = ReliabilityAwareHierarchicalFusion(
            input_dims={
                key: int(value)
                for key, value in checkpoint["feature_dims"].items()
            },
            num_classes=num_classes,
            **model_config,
        )
        if self.fusion_model.boundary_head is None:
            raise ValueError(
                "Continuous inference requires a fusion checkpoint trained "
                "with boundary targets"
            )
        self.fusion_model.load_state_dict(checkpoint["model_state"], strict=True)
        for modality, state in checkpoint.get("backbone_states", {}).items():
            if modality not in self.models:
                raise ValueError(
                    f"Fusion checkpoint has weights for unloaded modality {modality}"
                )
            self.models[modality]["model"].load_state_dict(state, strict=True)
        self.fusion_model.to(self.device).eval()
        self.fusion_metadata = {
            "checkpoint": str(checkpoint_path),
            "variant": checkpoint.get("variant"),
            "num_classes": num_classes,
            "boundary_head": self.fusion_model.boundary_head is not None,
        }

    @staticmethod
    def _load_class_names(classes_path: Path) -> tuple[list[str], int]:
        config = yaml.safe_load(classes_path.read_text(encoding="utf-8"))
        num_classes = int(config["num_classes"])
        classes = config["classes"]
        names = [str(classes[index]) for index in range(num_classes)]
        return names, num_classes

    def _build_model(
        self, modality: str, run_dir: Path, config: dict, checkpoint: dict
    ) -> dict:
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise ValueError(f"{modality} checkpoint has no model_state")
        model_cfg = config.get("model", {})
        num_classes = int(model_cfg.get("num_classes", self.num_classes))
        if num_classes != self.num_classes:
            raise ValueError(
                f"{modality} checkpoint has {num_classes} classes; "
                f"expected {self.num_classes}"
            )

        protocol = str(config.get("protocol", ""))
        if not protocol:
            raise ValueError(f"{modality} config has no protocol: {run_dir}")

        if modality == "skeleton":
            from src.data.skeleton.dataset import make_features
            from src.data.skeleton.transforms import val_transform
            from src.models.skeleton import build_model

            stream = str(model_cfg.get("stream", checkpoint.get("stream", "")))
            if not stream:
                raise ValueError(f"Skeleton stream missing from {run_dir}")
            data_config = {}
            data_cfg_value = config.get("data_cfg")
            if data_cfg_value:
                data_cfg_path = Path(data_cfg_value).expanduser()
                if not data_cfg_path.is_absolute():
                    data_cfg_path = PROJECT_ROOT / data_cfg_path
                if not data_cfg_path.is_file():
                    raise FileNotFoundError(
                        f"Skeleton data config not found: {data_cfg_path}"
                    )
                data_config = yaml.safe_load(
                    data_cfg_path.read_text(encoding="utf-8")
                ) or {}
            layout = data_config.get("layout", {})
            spatial_mode = str(layout.get("spatial_mode", "xy_conf"))
            if spatial_mode not in {"xy_conf", "xyz"}:
                raise ValueError(
                    f"Unsupported skeleton spatial mode {spatial_mode!r} "
                    f"in {run_dir}"
                )
            num_joints = int(
                model_cfg.get("num_joints", layout.get("num_joints", 17))
            )
            if int(layout.get("num_joints", num_joints)) != num_joints:
                raise ValueError(
                    f"Skeleton model/config joint counts disagree in {run_dir}"
                )
            parents = layout.get("parents")
            if parents is not None and len(parents) != num_joints:
                raise ValueError(
                    f"Skeleton parent layout has {len(parents)} joints; "
                    f"model expects {num_joints} in {run_dir}"
                )
            target_len = int(
                config.get("sequence", {}).get(
                    "target_len", checkpoint.get("target_len", 64)
                )
            )
            in_channels = int(checkpoint.get("in_channels", 11))
            model = build_model(
                arch=str(model_cfg.get("arch", model_cfg.get("name", ""))),
                num_classes=num_classes,
                num_joints=int(model_cfg.get("num_joints", 17)),
                in_channels=in_channels,
                target_len=target_len,
                dropout=float(model_cfg.get("dropout", 0.4)),
                tf_depth=int(model_cfg.get("tf_depth", 2)),
                tf_heads=int(model_cfg.get("tf_heads", 4)),
                drop_path=float(model_cfg.get("drop_path", 0.1)),
                part_drop=float(model_cfg.get("part_drop", 0.1)),
                graph_edges=model_cfg.get("graph_edges"),
                graph_center=model_cfg.get("graph_center"),
                parts=model_cfg.get("parts"),
            )
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.to(self.device).eval()
            if spatial_mode == "xyz":
                from src.data.skeleton.utd_mhad import normalize_utd_skeleton

                normalize_skeleton = normalize_utd_skeleton
            else:
                from src.data.processing.skeleton_processor import SkeletonProcessor

                normalize_skeleton = SkeletonProcessor().normalize
            return {
                "model": model,
                "protocol": protocol,
                "run_dir": run_dir,
                "stream": stream,
                "num_joints": num_joints,
                "in_channels": in_channels,
                "spatial_mode": spatial_mode,
                "has_confidence": spatial_mode == "xy_conf",
                "parents": parents,
                "target_len": target_len,
                "speed_aware_motion": bool(
                    config.get("speed_aware_motion", True)
                ),
                "make_features": make_features,
                "val_transform": val_transform,
                "normalize_skeleton": normalize_skeleton,
            }

        if modality == "imu":
            from src.data.imu.dataset import compute_stats, transform_imu_features
            from src.models.imu.architectures import build_imu_model

            feature_set = str(config.get("feature_set", "raw"))
            in_channels = int(model_cfg.get("in_channels", 3))
            raw_channels = len(self.imu_config["sensor"]["channels"])
            arch = str(model_cfg.get("arch", model_cfg.get("name", "")))
            model = build_imu_model(
                arch=arch,
                in_channels=in_channels,
                num_classes=num_classes,
                dropout=float(model_cfg.get("dropout", 0.3)),
            )
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.to(self.device).eval()
            sensor_hz = float(self.imu_config["sensor"]["sampling_rate"])
            window_size = int(self.imu_config["window"]["size"])
            stats_path = run_dir / "imu_stats.json"
            if stats_path.is_file():
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
            else:
                manifest_dir = config.get("manifest_dir")
                if manifest_dir:
                    manifest = Path(manifest_dir).expanduser()
                    if not manifest.is_absolute():
                        manifest = PROJECT_ROOT / manifest
                    manifest = manifest / "train.csv"
                else:
                    manifest = self.manifest_root / protocol / "imu" / "train.csv"
                if not manifest.is_file():
                    raise FileNotFoundError(
                        f"IMU stats and training manifest are missing: "
                        f"{stats_path}, {manifest}"
                    )
                stats = compute_stats(
                    str(manifest),
                    feature_set=feature_set,
                    sampling_rate=sensor_hz,
                )
            if len(stats["mu"]) != in_channels or len(stats["std"]) != in_channels:
                raise ValueError(
                    f"IMU stats have {len(stats['mu'])} channels, "
                    f"but the model expects {in_channels}"
                )
            return {
                "model": model,
                "protocol": protocol,
                "run_dir": run_dir,
                "feature_set": feature_set,
                "in_channels": in_channels,
                "raw_channels": raw_channels,
                "sampling_rate": sensor_hz,
                "window_size": window_size,
                "mu": stats["mu"],
                "std": stats["std"],
                "transform_imu_features": transform_imu_features,
            }

        from src.data.rgb.dataset import (
            MEAN,
            STD,
            resize_center_crop,
        )
        from src.models.rgb.video_backbone import build_video_model

        model = build_video_model(
            arch=str(model_cfg.get("arch", model_cfg.get("name", ""))),
            num_classes=num_classes,
            pretrained=False,
            dropout=float(model_cfg.get("dropout", 0.3)),
        )
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.to(self.device).eval()
        return {
            "model": model,
            "protocol": protocol,
            "run_dir": run_dir,
            "num_frames": int(self.rgb_config["sampling"]["num_frames"]),
            "size": int(self.rgb_config["transform"]["resize"]),
            "crop_pct": float(self.rgb_config["transform"]["crop_pct"]),
            "mean": np.asarray(MEAN, dtype=np.float32),
            "std": np.asarray(STD, dtype=np.float32),
            "resize_center_crop": resize_center_crop,
        }

    @torch.inference_mode()
    def predict_skeleton(
        self, skeleton_window: np.ndarray | None, already_normalized: bool = False
    ) -> np.ndarray | None:
        entry = self.models["skeleton"]
        if not _usable_skeleton_window(skeleton_window, entry):
            return None
        if not already_normalized:
            skeleton_window = entry["normalize_skeleton"](skeleton_window)
            if skeleton_window is None:
                return None
        clip, step = entry["val_transform"](
            skeleton_window, target_len=entry["target_len"]
        )
        features = entry["make_features"](
            clip,
            step,
            entry["stream"],
            speed_aware=entry["speed_aware_motion"],
            parents=entry.get("parents"),
        )
        logits = entry["model"](
            torch.from_numpy(features).float().unsqueeze(0).to(self.device)
        )
        return self._probabilities(logits, "skeleton")

    @torch.inference_mode()
    def predict_imu(self, imu_window: np.ndarray | None) -> np.ndarray | None:
        if imu_window is None:
            return None
        models = getattr(self, "models", {})
        entry = models.get("imu", {})
        raw_channels = int(entry.get("raw_channels", 3))
        if imu_window.ndim != 2 or imu_window.shape[1] != raw_channels:
            raise ValueError(
                f"Expected IMU window shape (T, {raw_channels}), "
                f"got {imu_window.shape}"
            )
        if len(imu_window) < 5 or not np.isfinite(imu_window).all():
            return None
        entry = self.models["imu"]
        features = entry["transform_imu_features"](
            imu_window, entry["feature_set"], entry["sampling_rate"]
        )
        target = entry["window_size"]
        if len(features) < target:
            pad = np.zeros((target - len(features), features.shape[1]), dtype=np.float32)
            features = np.concatenate((features, pad), axis=0)
        elif len(features) > target:
            start = (len(features) - target) // 2
            features = features[start:start + target]
        normalized = (features - entry["mu"]) / np.clip(entry["std"], 1e-6, None)
        tensor = torch.from_numpy(normalized.astype(np.float32)).transpose(0, 1)
        logits = entry["model"](tensor.unsqueeze(0).to(self.device))
        return self._probabilities(logits, "imu")

    @torch.inference_mode()
    def predict_rgb(self, frames: np.ndarray | None) -> np.ndarray | None:
        if frames is None or len(frames) < 2:
            return None
        import cv2

        entry = self.models["rgb"]
        indices = np.linspace(
            0, len(frames) - 1, entry["num_frames"]
        ).astype(np.int64)
        processed = []
        for frame in frames[indices]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = entry["resize_center_crop"](
                rgb, size=entry["size"], crop_pct=entry["crop_pct"]
            )
            processed.append(rgb)
        array = np.stack(processed).astype(np.float32) / 255.0
        array = (array - entry["mean"]) / entry["std"]
        tensor = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()
        logits = entry["model"](tensor.unsqueeze(0).to(self.device))
        return self._probabilities(logits, "rgb")

    @torch.inference_mode()
    def predict_skeleton_batch(
        self,
        windows: list[np.ndarray | None],
        already_normalized: bool = False,
        return_features: bool = False,
    ):
        entry = self.models["skeleton"]
        features_by_index = []
        batch_features = []
        for index, window in enumerate(windows):
            if not _usable_skeleton_window(window, entry):
                continue
            if not already_normalized:
                window = entry["normalize_skeleton"](window)
                if window is None:
                    continue
            clip, step = entry["val_transform"](
                window, target_len=entry["target_len"]
            )
            features = entry["make_features"](
                clip,
                step,
                entry["stream"],
                speed_aware=entry["speed_aware_motion"],
                parents=entry.get("parents"),
            )
            features_by_index.append(index)
            batch_features.append(features)

        results: list[np.ndarray | None] = [None] * len(windows)
        input_rows: list[np.ndarray | None] = [None] * len(windows)
        if batch_features:
            inputs = torch.from_numpy(np.stack(batch_features)).float().to(self.device)
            if return_features:
                if not hasattr(entry["model"], "extract_features"):
                    raise TypeError(
                        "Skeleton backbone does not expose temporal features"
                    )
                outputs = self._temporal_feature_batch(
                    entry["model"].extract_features(inputs),
                    "skeleton",
                    len(batch_features),
                )
            else:
                outputs = self._probability_batch(
                    entry["model"](inputs), "skeleton", len(batch_features)
                )
            input_values = inputs.detach().cpu().numpy()
            for index, row, input_row in zip(
                features_by_index, outputs, input_values
            ):
                results[index] = row
                input_rows[index] = input_row
        return (results, input_rows) if return_features else results

    @torch.inference_mode()
    def predict_imu_batch(
        self, windows: list[np.ndarray | None], return_features: bool = False
    ):
        entry = self.models["imu"]
        features_by_index = []
        batch_features = []
        target = entry["window_size"]
        raw_channels = int(entry.get("raw_channels", 3))
        for index, window in enumerate(windows):
            if (
                window is None
                or window.ndim != 2
                or window.shape[1] != raw_channels
                or len(window) < 5
                or not np.isfinite(window).all()
            ):
                continue
            features = entry["transform_imu_features"](
                window, entry["feature_set"], entry["sampling_rate"]
            )
            if len(features) < target:
                pad = np.zeros(
                    (target - len(features), features.shape[1]), dtype=np.float32
                )
                features = np.concatenate((features, pad), axis=0)
            elif len(features) > target:
                start = (len(features) - target) // 2
                features = features[start:start + target]
            normalized = (
                features - entry["mu"]
            ) / np.clip(entry["std"], 1e-6, None)
            batch_features.append(normalized.astype(np.float32).T)
            features_by_index.append(index)

        results: list[np.ndarray | None] = [None] * len(windows)
        input_rows: list[np.ndarray | None] = [None] * len(windows)
        if batch_features:
            inputs = torch.from_numpy(np.stack(batch_features)).to(self.device)
            if return_features:
                if not hasattr(entry["model"], "extract_features"):
                    raise TypeError("IMU backbone does not expose temporal features")
                outputs = self._temporal_feature_batch(
                    entry["model"].extract_features(inputs),
                    "imu",
                    len(batch_features),
                )
            else:
                outputs = self._probability_batch(
                    entry["model"](inputs), "imu", len(batch_features)
                )
            input_values = inputs.detach().cpu().numpy()
            for index, row, input_row in zip(
                features_by_index, outputs, input_values
            ):
                results[index] = row
                input_rows[index] = input_row
        return (results, input_rows) if return_features else results

    @torch.inference_mode()
    def predict_rgb_batch(
        self, frame_windows: list[np.ndarray | None], return_features: bool = False
    ):
        import cv2

        entry = self.models["rgb"]
        frame_indices = []
        batch_frames = []
        for index, frames in enumerate(frame_windows):
            if frames is None or len(frames) < 2:
                continue
            indices = np.linspace(
                0, len(frames) - 1, entry["num_frames"]
            ).astype(np.int64)
            processed = []
            for frame in frames[indices]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = entry["resize_center_crop"](
                    rgb, size=entry["size"], crop_pct=entry["crop_pct"]
                )
                processed.append(rgb)
            array = np.stack(processed).astype(np.float32) / 255.0
            array = (array - entry["mean"]) / entry["std"]
            batch_frames.append(array)
            frame_indices.append(index)

        results: list[np.ndarray | None] = [None] * len(frame_windows)
        input_rows: list[np.ndarray | None] = [None] * len(frame_windows)
        if batch_frames:
            inputs = torch.from_numpy(np.stack(batch_frames)).permute(
                0, 1, 4, 2, 3
            ).contiguous()
            inputs = inputs.to(self.device)
            if return_features:
                if not hasattr(entry["model"], "extract_features"):
                    raise TypeError("RGB backbone does not expose temporal features")
                outputs = self._temporal_feature_batch(
                    entry["model"].extract_features(inputs),
                    "rgb",
                    len(batch_frames),
                )
            else:
                outputs = self._probability_batch(
                    entry["model"](inputs), "rgb", len(batch_frames)
                )
            input_values = inputs.detach().cpu().numpy()
            for index, row, input_row in zip(
                frame_indices, outputs, input_values
            ):
                results[index] = row
                input_rows[index] = input_row
        return (results, input_rows) if return_features else results

    @torch.inference_mode()
    def predict_hierarchical_batch(
        self,
        skeleton_windows: list[np.ndarray | None],
        imu_windows: list[np.ndarray | None],
        rgb_windows: list[np.ndarray | None],
        already_normalized_skeleton: bool = False,
    ) -> list[dict | None]:
        if self.fusion_model is None:
            raise RuntimeError(
                "Feature-fusion inference requires a trained fusion checkpoint"
            )
        if self.fusion_model.boundary_head is None:
            raise RuntimeError(
                "Continuous inference requires a trained boundary head"
            )
        skeleton_features, skeleton_inputs = self.predict_skeleton_batch(
            skeleton_windows,
            already_normalized=already_normalized_skeleton,
            return_features=True,
        )
        imu_features, imu_inputs = self.predict_imu_batch(
            imu_windows, return_features=True
        )
        rgb_features, rgb_inputs = self.predict_rgb_batch(
            rgb_windows, return_features=True
        )
        batch_size = len(skeleton_windows)
        if not (
            len(imu_windows) == len(rgb_windows) == batch_size
        ):
            raise ValueError("Modality window batches have different lengths")

        results: list[dict | None] = [None] * batch_size
        feature_values = {
            "skeleton": skeleton_features,
            "imu": imu_features,
            "rgb": rgb_features,
        }
        inputs_by_modality = {
            "skeleton": skeleton_inputs,
            "imu": imu_inputs,
            "rgb": rgb_inputs,
        }
        valid_indices = [
            index for index in range(batch_size)
            if any(values[index] is not None for values in feature_values.values())
        ]
        if not valid_indices:
            return results

        feature_dimensions = {
            name: self.fusion_model.alignment[name].projection[0].in_features
            for name in self.fusion_model.modalities
        }
        features = {
            name: torch.as_tensor(
                np.stack([
                    self._normalize_temporal_feature(
                        values[index],
                        self.fusion_model.tokens,
                        feature_dimensions[name],
                    )
                    for index in valid_indices
                ]),
                dtype=torch.float32,
                device=self.device,
            )
            for name, values in feature_values.items()
        }
        missing_input_shapes = {
            "skeleton": (
                int(self.models["skeleton"]["in_channels"]),
                int(self.models["skeleton"]["target_len"]),
                int(self.models["skeleton"]["num_joints"]),
            ),
            "imu": (
                int(self.models["imu"]["in_channels"]),
                int(self.models["imu"]["window_size"]),
            ),
            "rgb": (
                int(self.models["rgb"]["num_frames"]),
                3,
                int(self.models["rgb"]["size"]),
                int(self.models["rgb"]["size"]),
            ),
        }
        model_inputs = {
            name: torch.as_tensor(
                np.stack([
                    values[index] if values[index] is not None else np.zeros(
                        missing_input_shapes[name], dtype=np.float32
                    )
                    for index in valid_indices
                ]),
                dtype=torch.float32,
                device=self.device,
            )
            for name, values in inputs_by_modality.items()
        }
        from src.fusion.quality import modality_quality_from_inputs

        quality = modality_quality_from_inputs(
            model_inputs["rgb"],
            model_inputs["skeleton"],
            model_inputs["imu"],
        )
        for name, values in feature_values.items():
            missing_rows = [
                row for row, index in enumerate(valid_indices)
                if values[index] is None
            ]
            if missing_rows:
                quality[name][missing_rows] = 0
        output = self.fusion_model(features, quality)
        token_probabilities = torch.softmax(
            output["action_logits"], dim=-1
        ).cpu().numpy()
        boundary_probabilities = torch.sigmoid(
            output["boundary_logits"]
        ).cpu().numpy()
        modality_weights = output["modality_weights"].cpu().numpy()
        for row_index, batch_index in enumerate(valid_indices):
            results[batch_index] = {
                "token_probs": token_probabilities[row_index],
                "boundary_probs": boundary_probabilities[row_index],
                "modality_weights": modality_weights[row_index],
            }
        return results

    @staticmethod
    def _normalize_temporal_feature(
        value: np.ndarray | None,
        token_count: int,
        feature_dim: int,
    ) -> np.ndarray:
        if value is None:
            return np.zeros((token_count, feature_dim), dtype=np.float32)

        array = np.asarray(value)
        if array.ndim != 2:
            raise ValueError(
                f"Temporal feature must be a 2-D array, got shape {array.shape}"
            )
        if array.shape[1] != feature_dim:
            raise ValueError(
                f"Temporal feature dimension mismatch: got {array.shape[1]}, "
                f"expected {feature_dim}"
            )
        if not np.isfinite(array).all():
            raise ValueError("Temporal feature contains non-finite values")
        if len(array) == token_count:
            return array.astype(np.float32, copy=False)
        if len(array) < 1:
            raise ValueError("Temporal feature has no temporal entries")

        indices = np.linspace(0, len(array) - 1, token_count)
        lower = np.floor(indices).astype(np.int64)
        upper = np.ceil(indices).astype(np.int64)
        fraction = (indices - lower).astype(np.float32)[..., None]
        normalized = (
            array[lower] * (1.0 - fraction) + array[upper] * fraction
        )
        return normalized.astype(np.float32, copy=False)

    @staticmethod
    def _temporal_feature_batch(
        features: torch.Tensor, modality: str, batch_size: int
    ) -> np.ndarray:
        if (
            features.ndim != 3
            or features.shape[0] != batch_size
            or features.shape[1] < 1
            or features.shape[2] < 1
        ):
            raise ValueError(
                f"{modality} backbone returned invalid temporal features "
                f"{tuple(features.shape)}"
            )
        values = features.detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{modality} backbone produced non-finite features")
        return values

    def _probability_batch(
        self, logits: torch.Tensor, modality: str, batch_size: int
    ) -> np.ndarray:
        if logits.ndim != 2 or logits.shape[0] != batch_size:
            raise ValueError(
                f"{modality} model returned unexpected logits shape "
                f"{tuple(logits.shape)} for batch size {batch_size}"
            )
        if logits.shape[1] != self.num_classes:
            raise ValueError(
                f"{modality} model returned {logits.shape[1]} classes; "
                f"expected {self.num_classes}"
            )
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{modality} model produced non-finite probabilities")
        return probabilities
    def _probabilities(self, logits: torch.Tensor, modality: str) -> np.ndarray:
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError(
                f"{modality} model returned unexpected logits shape "
                f"{tuple(logits.shape)}"
            )
        if logits.shape[1] != self.num_classes:
            raise ValueError(
                f"{modality} model returned {logits.shape[1]} classes; "
                f"expected {self.num_classes}"
            )
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError(f"{modality} model produced non-finite probabilities")
        return probabilities
