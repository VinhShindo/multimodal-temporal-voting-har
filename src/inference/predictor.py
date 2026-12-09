"""Checkpoint-faithful predictors for continuous MMAct inference."""
from __future__ import annotations

import csv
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
            manifest = self.manifest_root / protocol / "imu" / "train.csv"
            if not manifest.is_file():
                raise FileNotFoundError(
                    f"IMU training manifest for checkpoint not found: {manifest}"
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
        in_channels = int(entry.get("in_channels", 3))
        if imu_window.ndim != 2 or imu_window.shape[1] != in_channels:
            raise ValueError(
                f"Expected IMU window shape (T, {in_channels}), "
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
    ) -> list[np.ndarray | None]:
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
        if batch_features:
            inputs = torch.from_numpy(np.stack(batch_features)).float().to(self.device)
            logits = entry["model"](inputs)
            probabilities = self._probability_batch(
                logits, "skeleton", len(batch_features)
            )
            for index, row in zip(features_by_index, probabilities):
                results[index] = row
        return results

    @torch.inference_mode()
    def predict_imu_batch(
        self, windows: list[np.ndarray | None]
    ) -> list[np.ndarray | None]:
        entry = self.models["imu"]
        features_by_index = []
        batch_features = []
        target = entry["window_size"]
        in_channels = int(entry.get("in_channels", 3))
        for index, window in enumerate(windows):
            if (
                window is None
                or window.ndim != 2
                or window.shape[1] != in_channels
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
        if batch_features:
            inputs = torch.from_numpy(np.stack(batch_features)).to(self.device)
            logits = entry["model"](inputs)
            probabilities = self._probability_batch(
                logits, "imu", len(batch_features)
            )
            for index, row in zip(features_by_index, probabilities):
                results[index] = row
        return results

    @torch.inference_mode()
    def predict_rgb_batch(
        self, frame_windows: list[np.ndarray | None]
    ) -> list[np.ndarray | None]:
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
        if batch_frames:
            inputs = torch.from_numpy(np.stack(batch_frames)).permute(
                0, 1, 4, 2, 3
            ).contiguous()
            logits = entry["model"](inputs.to(self.device))
            probabilities = self._probability_batch(
                logits, "rgb", len(batch_frames)
            )
            for index, row in zip(frame_indices, probabilities):
                results[index] = row
        return results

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


def fuse_probs(
    probs_dict: dict[str, np.ndarray | None],
    weights: dict[str, float] | None = None,
) -> np.ndarray | None:
    """Average modality probabilities, renormalizing over available modalities."""
    if weights is None:
        weights = {"skeleton": 1.0, "imu": 1.0, "rgb": 1.0}

    fused = None
    total_weight = 0.0
    for modality, probabilities in probs_dict.items():
        if probabilities is None:
            continue
        weight = float(weights.get(modality, 0.0))
        if weight <= 0:
            continue
        if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
            raise ValueError(f"Invalid {modality} probability vector")
        if fused is None:
            fused = np.zeros_like(probabilities, dtype=np.float64)
        elif probabilities.shape != fused.shape:
            raise ValueError("Modalities returned different probability shapes")
        fused += weight * probabilities
        total_weight += weight

    if fused is None or total_weight <= 0:
        return None
    return (fused / total_weight).astype(np.float32)
